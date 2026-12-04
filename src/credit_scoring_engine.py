"""
Motor de reglas de scoreo crediticio + staging IFRS 9.

Qué es esto, sin adornos: un motor de reglas, no un modelo estimado.
Nadie corrió una regresión logística sobre una cartera real para sacar
estos pesos. El logit es un intercepto más ajustes por tramos
(DTI, días de mora, antigüedad, estabilidad laboral) fijados por
criterio de riesgo, y la PD sale de ese logit por la sigmoide. Lo que
sí es real: la aritmética es la misma que corre en producción en el
API Java espejo (`credit-risk-scoring-api-java`, `ScoringService.java`),
caso por caso, con los mismos números; y el intercepto se recalibró
el 4 dic 2026 sobre 50,000 préstamos reales de LendingClub, de modo
que la PD media predicha (19.14%) casi iguala la tasa de default
observada (19.41%). Ver `docs/recalibration-2026-12-04.md`. Este
módulo es el gemelo en Python de ese servicio; si los dos discrepan
en una solicitud, el bug está en uno de los dos y los tests de
paridad lo cazan.

La física del asunto, en dos ideas:

1. Un score es una regla logarítmica, no una nota de examen. La
   escala 300-850 con base 600 y PDO 40 dice: en 600 puntos las odds
   de ser bueno son 10:1, y cada 40 puntos las odds se duplican. Es la
   misma idea que una escala de decibelios o de magnitud sísmica: una
   diferencia fija de puntos significa un factor fijo de odds, no una
   suma fija de riesgo. Por eso el score se calcula en log-odds y no
   en PD directamente: en log-odds el mundo es lineal y se puede
   sumar evidencia; en PD, no.

2. La pérdida esperada es un valor esperado en el sentido de la
   física estadística: EL = PD x LGD x EAD es el promedio sobre
   muchos créditos idénticos, no una predicción sobre este crédito.
   Igual que la temperatura es el promedio de la energía cinética de
   muchas partículas y no dice nada de una sola: un crédito con
   EL $2,881 no "perderá" $2,881; de cada 100 créditos como él,
   unos 3.6 dejarán de pagar y la pérdida media por crédito será
   esa. Confundir el promedio con el caso individual es el error
   conceptual más caro de todo el riesgo de crédito.

IFRS 9 en una frase por etapa: Stage 1 es "nada ha cambiado desde
que se originó el crédito, provisiona 12 meses"; Stage 2 es "el
riesgo subió de forma significativa (SICR: la PD a 12 meses se
duplicó contra originación, o 30+ días de mora), provisiona toda la
vida del crédito"; Stage 3 es "ya es un hecho: 90+ días de mora,
el crédito está en default y la PD efectiva es 1.0". La PD lifetime
es supervivencia compuesta: 1 - (1 - PD)^años, la misma fórmula
que la probabilidad de que un átomo decaiga en N periodos.

Alineado con CNBV CUB e IFRS 9 / NIIF 9 (pérdida crediticia
esperada). Autor: Wembley Emmanuel Ibarra Tepato.
"""

import math

import numpy as np
import pandas as pd

from datetime import datetime
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Calibración. Todos los números que el scorecard cree, en un solo lugar
# y fuera de la lógica, igual que `scorecard:` en el application.yml del
# API Java. Un oficial de riesgos audita el modelo leyendo esto, no el
# código. Cambia un peso aquí y todo el motor re-precios; cámbialo en
# el código y nadie lo encuentra.
# ---------------------------------------------------------------------------

BASE_SCORE = 600.0        # Score en las odds ancla (10:1).
PDO = 40.0                # Puntos que duplican las odds de ser bueno.
TARGET_ODDS = 10.0        # Odds buenas:malas en el score base. (10:1,
                          # no 50:1: el README original decía 50:1 y el
                          # código traía 10.0. El código manda; el
                          # README mentía. Corregido, ver README.)
ANNUAL_RATE = 0.35        # Tasa nominal anual para construir la cuota.
LOGIT_INTERCEPT = -1.2069  # El prior, antes de pesar ninguna evidencia.
# Recalibrado el 4 dic 2026 sobre 50,000 préstamos reales de
# LendingClub (era -1.8 con datos sintéticos): corrección de nivel,
# no un modelo nuevo. Los pesos por banda no se tocaron. Con el
# intercepto viejo el motor predecía una PD media de 12.96% contra
# un default observado de 19.41%; con -1.2069 predice 19.14%.
# Cada score baja 34.25 puntos; el mejor alcanzable es 655 y el
# umbral de aprobación automática (680) queda fuera de alcance:
# ningún perfil se auto-aprueba por ahora, y bajar el umbral para
# recuperarlo sería aprobar créditos más riesgosos con el mismo
# sello. Ver docs/recalibration-2026-12-04.md.

DTI_HIGH = 0.50           # DTI > 50%: +1.35 al logit.
DTI_HIGH_WEIGHT = 1.35
DTI_MID = 0.40            # DTI 40-50%: +0.70.
DTI_MID_WEIGHT = 0.70
DTI_LOW = 0.25            # DTI < 25%: -0.55 (evidencia a favor).
DTI_LOW_WEIGHT = -0.55

MORA_SEVERE_DAYS = 90     # 90+ días: default, +2.20 al logit.
MORA_SEVERE_WEIGHT = 2.20
MORA_MILD_DAYS = 30       # 30-89 días: +1.10.
MORA_MILD_WEIGHT = 1.10
MORA_CLEAN_WEIGHT = -0.60  # Sin mora histórica: -0.60.

HISTORY_LONG_MONTHS = 36  # 36+ meses de historial: -0.50.
HISTORY_LONG_WEIGHT = -0.50
HISTORY_SHORT_MONTHS = 12  # < 12 meses: +0.45.
HISTORY_SHORT_WEIGHT = 0.45

STABILITY_LONG_MONTHS = 24  # 24+ meses en el empleo: -0.40.
STABILITY_LONG_WEIGHT = -0.40
STABILITY_SHORT_MONTHS = 6  # < 6 meses: +0.50.
STABILITY_SHORT_WEIGHT = 0.50

LGD_DEFAULT = 0.45        # Severidad si la solicitud no la declara.
PD_ORIGINACION_DEFAULT = 0.03  # PD de originación si no se declara.

REJECT_SCORE = 520        # Debajo de aquí la respuesta siempre es no.
AUTO_SCORE = 680          # Aprobación automática desde aquí...
AUTO_DTI_MAX = 0.35       # ...si el DTI no pasa de 35%.
CONDITIONAL_SCORE = 580   # Aprobación condicionada desde aquí...
CONDITIONAL_DTI_MAX = 0.45  # ...si el DTI no pasa de 45%.
REJECT_DTI = 0.60         # Arriba de 60% de DTI no queda holgura para
                          # un choque (una quincena perdida, una
                          # urgencia médica): el modelo deja de prestar.

SICR_RATIO = 2.0          # La PD a 12m se duplicó contra originación.


def _round2(value: float) -> float:
    """Redondeo a 2 decimales, mitad hacia arriba.

    Java usa Math.round (mitad hacia arriba) y Python usa round()
    bancario (mitad al par). Para que el gemelo Java y este motor den
    el mismo centavo en la misma solicitud, el redondeo se hace a
    mano: floor(x * 100 + 0.5) / 100.
    """
    return math.floor(value * 100.0 + 0.5) / 100.0


def _round_half_up(value: float) -> int:
    """Redondeo a entero, mitad hacia arriba (Math.round de Java)."""
    return int(math.floor(value + 0.5))


class CreditScoringEngine:
    """
    Scorecard paramétrico estilo FICO (escala 300-850, base 600,
    PDO 40) con:

    - Weight of Evidence (WoE) e Information Value (IV): cuánto
      separa cada variable a buenos de malos.
    - Staging IFRS 9 (Stage 1/2/3) y pérdida esperada EL = PD x LGD
      x EAD.
    - Gobernanza del modelo: Kolmogorov-Smirnov (KS), Gini/AUROC
      y Population Stability Index (PSI).
    """

    def __init__(self, base_score: float = BASE_SCORE,
                 target_odds: float = TARGET_ODDS, pdo: float = PDO):
        self.base_score = base_score
        self.target_odds = target_odds
        self.pdo = pdo
        # factor y offset son la regla de conversión log-odds -> puntos:
        # score = offset + factor * ln(odds). Con PDO 40, factor =
        # 40 / ln(2): cada 40 puntos, ln(odds) crece ln(2), o sea las
        # odds se duplican. El offset ancla la regla en 600 puntos
        # cuando las odds son 10:1.
        self.factor = pdo / math.log(2.0)
        self.offset = base_score - self.factor * math.log(target_odds)

    # -- pipeline por solicitud -------------------------------------------
    # Cuota -> DTI -> log-odds -> PD -> score 300-850 -> stage IFRS 9 ->
    # pérdida esperada -> decisión. El mismo orden que el ScoringService
    # de Java, paso por paso.

    def evaluate_applicant(self, data: dict) -> dict:
        monthly_income = float(data.get("ingreso_mensual_neto", 0.0))
        requested_amount = float(data.get("monto_solicitado", 0.0))
        term_months = int(data.get("plazo_meses", 12))
        existing_debts = float(data.get("deudas_actuales_mensuales", 0.0))
        historical_delinquency_days = int(data.get("max_dias_mora_historica", 0))
        credit_history_months = int(data.get("antiguedad_crediticia_meses", 0))
        employment_stability_months = int(data.get("estabilidad_laboral_meses", 0))
        lgd = float(data.get("lgd_severidad", LGD_DEFAULT))
        pd_originacion = float(data.get("pd_originacion", PD_ORIGINACION_DEFAULT))

        monthly_payment = self._monthly_payment(requested_amount, term_months)

        # El DTI es el presupuesto de energía del solicitante: ingreso
        # que entra, servicio de deuda que sale. Se calcula CON la
        # cuota nueva incluida, porque la pregunta es si puede cargar
        # el crédito que pide, no las deudas que ya tiene.
        total_monthly_debt = existing_debts + monthly_payment
        dti = (total_monthly_debt / monthly_income) if monthly_income > 0 else 1.0

        logit = self._logit(dti, historical_delinquency_days,
                            credit_history_months, employment_stability_months)

        # La sigmoide: la misma función que en Fermi-Dirac, por la
        # misma razón: salida acotada entre 0 y 1 a partir de una
        # entrada no acotada. exp(-logit) son las odds en contra del
        # default, invertidas.
        pd_12m = float(1.0 / (1.0 + math.exp(-logit)))
        odds = (1.0 - pd_12m) / max(pd_12m, 1e-9)
        score = self._score_from_odds(odds)

        ifrs9_stage, effective_pd = self._stage_ifrs9(
            pd_12m, pd_originacion, historical_delinquency_days, term_months)

        expected_loss_mxn = requested_amount * effective_pd * lgd

        decision, reason, max_approved_amount = self._decide(
            dti, score, monthly_income, requested_amount, term_months,
            historical_delinquency_days)

        return {
            "timestamp": datetime.now().isoformat(),
            "score": score,
            "probabilidad_default_12m_pct": _round2(pd_12m * 100.0),
            "ifrs9_stage": ifrs9_stage,
            "expected_loss_ecl_mxn": _round2(expected_loss_mxn),
            "decision": decision,
            "motivo": reason,
            "cuota_mensual_estimada": _round2(monthly_payment),
            "ratio_dti_pct": _round2(dti * 100.0),
            "monto_maximo_sugerido": _round2(max_approved_amount),
        }

    def score_batch(self, applicants: List[dict]) -> List[dict]:
        """Puntúa una lista de solicitudes en orden (gemelo del
        `scoreBatch` del API Java)."""
        return [self.evaluate_applicant(a) for a in applicants]

    @staticmethod
    def _monthly_payment(amount: float, term_months: int) -> float:
        # La cuota de una anualidad: un crédito es una serie
        # geométrica, y la cuota mensual es la cantidad que hace que
        # el valor presente de todas las cuotas iguale el principal
        # a la tasa mensual.
        monthly_rate = ANNUAL_RATE / 12.0
        if monthly_rate > 0 and term_months > 0:
            return (amount * monthly_rate) / (1.0 - (1.0 + monthly_rate) ** (-term_months))
        return amount / max(term_months, 1)

    @staticmethod
    def _logit(dti: float, mora_days: int, history_months: int,
               stability_months: int) -> float:
        # El log-odds: cada pieza de evidencia empuja el logit hacia
        # arriba (más riesgo) o hacia abajo (más seguro). Los pesos
        # son calibrados, no adivinados: un DTI arriba de 50% suma
        # 1.35 al logit porque, históricamente, esos acreditados
        # incumplen mucho más a menudo. Las bandas son funciones escalón
        # a propósito: el underwriting quiere umbrales que un humano
        # pueda explicar en comité.
        logit = LOGIT_INTERCEPT
        if dti > DTI_HIGH:
            logit += DTI_HIGH_WEIGHT
        elif dti > DTI_MID:
            logit += DTI_MID_WEIGHT
        elif dti < DTI_LOW:
            logit += DTI_LOW_WEIGHT
        if mora_days >= MORA_SEVERE_DAYS:
            logit += MORA_SEVERE_WEIGHT
        elif mora_days >= MORA_MILD_DAYS:
            logit += MORA_MILD_WEIGHT
        elif mora_days == 0:
            logit += MORA_CLEAN_WEIGHT
        if history_months >= HISTORY_LONG_MONTHS:
            logit += HISTORY_LONG_WEIGHT
        elif history_months < HISTORY_SHORT_MONTHS:
            logit += HISTORY_SHORT_WEIGHT
        if stability_months >= STABILITY_LONG_MONTHS:
            logit += STABILITY_LONG_WEIGHT
        elif stability_months < STABILITY_SHORT_MONTHS:
            logit += STABILITY_SHORT_WEIGHT
        return logit

    def _score_from_odds(self, odds: float) -> int:
        # La escala 300-850 es una regla de log-odds: cada PDO puntos
        # (40) duplica las odds de ser bueno. Base 600 a odds 10:1 es
        # el ancla; todo lo demás se mide desde ahí. El recorte en 300
        # y 850 es honestidad, no generosidad: más allá de esas odds
        # el modelo está extrapolando, y un score no debe pretender
        # saber más de lo que los datos dicen.
        raw = self.offset + self.factor * math.log(odds)
        return int(min(850, max(300, _round_half_up(raw))))

    @staticmethod
    def _stage_ifrs9(pd_12m: float, pd_originacion: float, mora_days: int,
                     term_months: int) -> Tuple[str, float]:
        # Stage 2 es el modelo admitiendo que el mundo cambió. Cuando
        # la PD a 12 meses se duplicó contra originación (SICR) o el
        # acreditado trae 30+ días de mora, el horizonte se estira de
        # 12 meses a toda la vida del crédito. La PD lifetime es la
        # probabilidad de supervivencia compuesta en los años que
        # quedan: 1 - (1 - PD)^años.
        sicr_triggered = (
            (pd_12m / max(pd_originacion, 1e-6)) >= SICR_RATIO
            or mora_days >= MORA_MILD_DAYS
        )
        if mora_days >= MORA_SEVERE_DAYS:
            return "STAGE_3_DEFAULT", 1.0
        if sicr_triggered:
            years = max(term_months / 12.0, 1.0)
            return "STAGE_2_LIFETIME_SICR", float(1.0 - (1.0 - pd_12m) ** years)
        return "STAGE_1_PERFORMING_12M", pd_12m

    @staticmethod
    def _decide(dti: float, score: int, monthly_income: float,
                requested_amount: float, term_months: int,
                mora_days: int) -> Tuple[str, str, float]:
        # La política de underwriting, en el orden en que se aplica
        # de verdad. El rechazo se revisa primero y es absoluto: una
        # mora de 90+ días, un DTI arriba de 60% o un score debajo de
        # 520 significa que el crédito está fuera de apetito, y
        # ninguna otra fortaleza lo rescata.
        if mora_days >= MORA_SEVERE_DAYS or dti > REJECT_DTI or score < REJECT_SCORE:
            return ("RECHAZADO",
                    "Riesgo crediticio fuera de apetito (DTI elevado o morosidad severa).",
                    0.0)
        if score >= AUTO_SCORE and dti <= AUTO_DTI_MAX:
            return ("APROBADO_AUTOMATICO",
                    "Perfil con excelente solvencia y bajo riesgo de cartera.",
                    requested_amount)
        if score >= CONDITIONAL_SCORE and dti <= CONDITIONAL_DTI_MAX:
            return ("APROBADO_CONDICIONADO",
                    "Aprobado con ajuste de monto para mantener DTI saludable.",
                    min(requested_amount, monthly_income * 0.35 * term_months))
        return ("REVISION_MANUAL",
                "Requiere análisis documental complementario por área de riesgos.",
                min(requested_amount * 0.75, monthly_income * 0.30 * term_months))

    # -- calibración y gobernanza ------------------------------------------

    @staticmethod
    def compute_woe_iv(df: pd.DataFrame, feature_col: str, target_col: str,
                       bins: int = 5) -> Tuple[pd.DataFrame, float]:
        """
        Weight of Evidence (WoE) e Information Value (IV) con
        suavizado de Laplace.

        WoE es el logaritmo del cociente entre la proporción de
        buenos y la proporción de malos en un tramo: ln(%buenos /
        %malos). Un WoE positivo dice "en este tramo hay más buenos
        de lo que toca"; uno negativo, lo contrario. Es la misma
        cantidad que el logaritmo de la razón de verosimilitudes de
        la teoría de detección de señales: cuánta evidencia aporta
        el tramo a favor de que el crédito sea bueno.

        IV suma (dist_buenos - dist_malos) * WoE sobre los tramos:
        mide cuánta información total trae la variable para separar
        buenos de malos. Regla práctica: < 0.02 inútil, 0.02-0.10
        débil, 0.10-0.30 media, > 0.30 fuerte. Un IV > 0.50 suele
        ser sospechoso: la variable huele a fuga de información.
        """
        working = df[[feature_col, target_col]].copy()
        working["bucket"] = pd.qcut(working[feature_col], q=bins, duplicates="drop")
        if working["bucket"].nunique() < 2:
            # La variable tiene tan pocos valores distintos que los
            # quintiles colapsan en un solo tramo y el IV saldría 0
            # por construcción, no por falta de señal. Le pasa al
            # proxy de mora: solo toma 0/45/120 y el 67% de la
            # cartera es 0, así que hasta el percentil 60 sigue
            # siendo 0. En ese caso el tramo natural es el valor
            # mismo: un tramo por valor distinto.
            working["bucket"] = working[feature_col].astype(str)
        grouped = working.groupby("bucket", observed=False)[target_col].agg(["count", "sum"])
        grouped.columns = ["total", "bads"]
        grouped["goods"] = grouped["total"] - grouped["bads"]
        dist_good = (grouped["goods"] + 0.5) / (grouped["goods"].sum() + 0.5 * len(grouped))
        dist_bad = (grouped["bads"] + 0.5) / (grouped["bads"].sum() + 0.5 * len(grouped))
        grouped["woe"] = np.log(dist_good / dist_bad)
        grouped["iv_component"] = (dist_good - dist_bad) * grouped["woe"]
        total_iv = float(grouped["iv_component"].sum())
        return grouped.reset_index(), round(total_iv, 4)

    @staticmethod
    def compute_ks_and_gini(y_true: np.ndarray, pd_scores: np.ndarray) -> Dict[str, float]:
        """
        Kolmogorov-Smirnov (KS), AUROC y Gini (2*AUC - 1).

        KS es la distancia máxima entre la distribución acumulada de
        los malos y la de los buenos, ordenados por PD: en qué punto
        del ranking el modelo más separa a unos de otros. Gini es el
        área entre la curva ROC y la diagonal, normalizada: 0 es
        lanzar una moneda, 1 es separación perfecta. Los dos miden
        discriminación, no calibración: un modelo puede ordenar bien
        y aun así estimar mal el nivel de la PD.
        """
        order = np.argsort(pd_scores)[::-1]
        y_sorted = y_true[order]
        n_bad = np.sum(y_sorted == 1)
        n_good = np.sum(y_sorted == 0)
        cum_bad = np.cumsum(y_sorted == 1) / max(n_bad, 1)
        cum_good = np.cumsum(y_sorted == 0) / max(n_good, 1)
        ks_stat = float(np.max(np.abs(cum_bad - cum_good)))
        # AUROC trapezoidal sobre las acumuladas. (NumPy 2.x renombró
        # trapz a trapezoid; se usa el que exista.)
        trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        auc = float(trapezoid(cum_bad, cum_good))
        gini = 2.0 * auc - 1.0
        return {
            "ks_statistic": round(ks_stat, 4),
            "auroc": round(auc, 4),
            "gini_coefficient": round(gini, 4),
        }

    @staticmethod
    def compute_psi(expected_scores: np.ndarray, actual_scores: np.ndarray,
                    bins: int = 10) -> Dict[str, object]:
        """
        Population Stability Index (PSI): cuánto se movió la
        distribución de scores entre la población de desarrollo y la
        de producción.

        PSI = suma sobre bandas de (pct_actual - pct_esperado) *
        ln(pct_actual / pct_esperado). Es una divergencia: cero si
        las distribuciones son idénticas, y crece cuando la
        población que llega ya no se parece a la que calibró el
        modelo. < 0.10 estable, 0.10-0.25 vigilar, > 0.25 recalibrar.
        Un PSI alto no dice que el modelo esté mal: dice que el
        mundo cambió y hay que volver a mirar.
        """
        quantiles = np.linspace(0, 100, bins + 1)
        breakpoints = np.percentile(expected_scores, quantiles)
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        exp_counts, _ = np.histogram(expected_scores, bins=breakpoints)
        act_counts, _ = np.histogram(actual_scores, bins=breakpoints)
        exp_pct = np.clip(exp_counts / max(len(expected_scores), 1), 1e-4, None)
        act_pct = np.clip(act_counts / max(len(actual_scores), 1), 1e-4, None)
        psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
        if psi_val < 0.10:
            status = "STABLE_NO_DRIFT"
        elif psi_val < 0.25:
            status = "MODERATE_DRIFT_MONITOR"
        else:
            status = "SIGNIFICANT_DRIFT_RECALIBRATE"
        return {"psi": round(psi_val, 4), "drift_status": status}


if __name__ == "__main__":
    engine = CreditScoringEngine()
    sample = {
        "ingreso_mensual_neto": 58000,
        "monto_solicitado": 180000,
        "plazo_meses": 24,
        "deudas_actuales_mensuales": 6500,
        "max_dias_mora_historica": 0,
        "antiguedad_crediticia_meses": 48,
        "estabilidad_laboral_meses": 30,
    }
    print(engine.evaluate_applicant(sample))
