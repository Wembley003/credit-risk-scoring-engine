"""
Pipeline Bronce -> Plata -> Oro del motor de scoreo.

La idea es la misma que en los proyectos hermanos (spark-etl,
azure-lake): cada capa tiene un solo trabajo y la siguiente solo lee
la anterior. Si la capa Oro da un número raro, se baja a la Plata a
ver el crédito, y de ahí al Bronce a ver el dato crudo. Nada se
reescribe en el camino: el Bronce preserva lo que llegó, la Plata
valida y puntúa, el Oro agrega.

- Bronce: solicitudes tal como llegaron (CSV crudo). Sin limpieza,
  sin imputación, sin deduplicación: es el registro de lo que se
  recibió, y si un dato venía mal, ahí queda la evidencia.
- Plata: solicitudes validadas y puntuadas por el motor
  (score, PD a 12 meses, stage IFRS 9, EL, decisión, DTI, cuota).
  Una fila por solicitud, con todas las salidas del motor.
- Oro: agregados para gobierno del modelo y para BI: métricas de
  discriminación (KS, AUROC, Gini) y estabilidad (PSI), IV por
  variable, y la tabla estrella por banda de score que alimenta
  Power BI / Tableau.

Autor: Wembley Emmanuel Ibarra Tepato.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .credit_scoring_engine import CreditScoringEngine

__all__ = [
    "REQUIRED_COLUMNS",
    "load_bronze",
    "validate_bronze",
    "score_to_silver",
    "gold_validation",
    "gold_score_band_table",
    "gold_expected_loss_by_stage",
    "run_pipeline",
]

REQUIRED_COLUMNS = (
    "ingreso_mensual_neto",
    "monto_solicitado",
    "plazo_meses",
    "deudas_actuales_mensuales",
    "max_dias_mora_historica",
    "antiguedad_crediticia_meses",
    "estabilidad_laboral_meses",
)

# Columnas opcionales con default calibrado (las mismas del motor).
OPTIONAL_COLUMNS = ("lgd_severidad", "pd_originacion")


def load_bronze(path: str | Path) -> pd.DataFrame:
    """Lee el CSV crudo de solicitudes. Bronce: no toca nada."""
    return pd.read_csv(path)


def validate_bronze(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el Bronce antes de puntuar.

    Reglas: columnas requeridas presentes, sin nulos en ellas,
    ingreso no negativo, monto y plazo positivos, mora no negativa.
    El ingreso puede ser 0: LendingClub registra annual_inc = 0
    en 13 préstamos (ingreso no declarado) y el motor los tasa
    con DTI 1.0, el máximo — un ingreso cero no es un dato roto,
    es un acreditado sin ingreso declarado. Devuelve una copia;
    el Bronce original no se modifica.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes en Bronce: {missing}")
    working = df.copy()
    if working[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Bronce con nulos en columnas requeridas")
    if (working["ingreso_mensual_neto"] < 0).any():
        raise ValueError("ingreso_mensual_neto no puede ser negativo")
    if (working["monto_solicitado"] <= 0).any():
        raise ValueError("monto_solicitado debe ser > 0")
    if (working["plazo_meses"] <= 0).any():
        raise ValueError("plazo_meses debe ser > 0")
    if (working["max_dias_mora_historica"] < 0).any():
        raise ValueError("max_dias_mora_historica no puede ser negativa")
    return working


def score_to_silver(df: pd.DataFrame,
                    engine: CreditScoringEngine | None = None) -> pd.DataFrame:
    """Puntúa cada solicitud del Bronce validado. Plata: una fila por
    solicitud con todas las salidas del motor."""
    engine = engine or CreditScoringEngine()
    records = df.to_dict(orient="records")
    scored = engine.score_batch(records)
    silver = df.reset_index(drop=True).copy()
    for key in ("score", "probabilidad_default_12m_pct", "ifrs9_stage",
                "expected_loss_ecl_mxn", "decision", "motivo",
                "cuota_mensual_estimada", "ratio_dti_pct",
                "monto_maximo_sugerido"):
        silver[key] = [row[key] for row in scored]
    silver["timestamp"] = [row["timestamp"] for row in scored]
    return silver


def gold_validation(silver: pd.DataFrame, target_col: str = "default_observado",
                    reference_scores: np.ndarray | None = None) -> dict:
    """Oro de validación: KS, AUROC, Gini e IV por variable.

    Necesita la columna de default observado (0/1) en la Plata.
    Las filas sin desenlace (Late / En gracia, default NaN) se
    excluyen: no son ni buenas ni malas y no pueden entrar en el
    KS ni en el IV. Si se pasa `reference_scores` (scores de
    desarrollo), calcula además el PSI contra la Plata actual.
    """
    if target_col not in silver.columns:
        raise ValueError(f"Plata sin columna de default observado: {target_col}")
    silver = silver.dropna(subset=[target_col])
    y_true = silver[target_col].to_numpy()
    pd_scores = (silver["probabilidad_default_12m_pct"].to_numpy() / 100.0)
    metrics = CreditScoringEngine.compute_ks_and_gini(y_true, pd_scores)
    iv = {}
    for feature in ("ratio_dti_pct", "max_dias_mora_historica",
                    "antiguedad_crediticia_meses", "estabilidad_laboral_meses"):
        _, total_iv = CreditScoringEngine.compute_woe_iv(silver, feature, target_col)
        iv[feature] = total_iv
    result = {"ks_auroc_gini": metrics, "iv_por_variable": iv}
    if reference_scores is not None:
        result["psi"] = CreditScoringEngine.compute_psi(
            reference_scores, silver["score"].to_numpy())
    return result


def gold_score_band_table(silver: pd.DataFrame,
                          reference_silver: pd.DataFrame | None = None) -> pd.DataFrame:
    """Oro para BI: tabla estrella por banda de score.

    Una fila por banda, con solicitudes evaluadas, tasa de
    aprobación, PD calibrada (promedio de la PD del motor en la
    banda), PD observada, KS acumulado y DTI promedio. Es la tabla
    que alimenta `bi_powerbi_tableau/datasets_estrella/`.

    Si se pasa `reference_silver` (población de desarrollo), la
    columna PSI_Banda trae la contribución de cada banda al PSI
    total contra esa referencia: (pct_actual - pct_esperado) *
    ln(pct_actual / pct_esperado). Sin referencia no hay PSI por
    banda que calcular, y la columna queda vacía en vez de
    inventar un número.
    """
    bands = pd.cut(
        silver["score"],
        bins=[299, 549, 619, 679, 739, 850],
        labels=["01_Subprime_Critico", "02_Subprime_Revision", "03_Near_Prime",
                "04_Prime", "05_Super_Prime"],
    )
    working = silver.assign(banda=bands)
    ref_shares = None
    if reference_silver is not None:
        ref_bands = pd.cut(
            reference_silver["score"],
            bins=[299, 549, 619, 679, 739, 850],
            labels=["01_Subprime_Critico", "02_Subprime_Revision", "03_Near_Prime",
                    "04_Prime", "05_Super_Prime"],
        )
        ref_shares = ref_bands.value_counts(normalize=True)
    rows = []
    for banda, group in working.groupby("banda", observed=True):
        lo, hi = {"01_Subprime_Critico": (300, 549),
                  "02_Subprime_Revision": (550, 619),
                  "03_Near_Prime": (620, 679),
                  "04_Prime": (680, 739),
                  "05_Super_Prime": (740, 850)}[banda]
        n = len(group)
        approved = group["decision"].isin(
            ["APROBADO_AUTOMATICO", "APROBADO_CONDICIONADO"]).mean()
        pd_cal = group["probabilidad_default_12m_pct"].mean() / 100.0
        pd_obs = (group["default_observado"].mean()
                  if "default_observado" in group else float("nan"))
        psi_band = None
        if ref_shares is not None:
            act_pct = n / len(working)
            exp_pct = float(ref_shares.get(banda, 0.0))
            act_pct = max(act_pct, 1e-4)
            exp_pct = max(exp_pct, 1e-4)
            psi_band = round(float((act_pct - exp_pct) * np.log(act_pct / exp_pct)), 4)
        rows.append({
            "Banda_Score_FICO": banda,
            "Rango_Puntos": f"{lo}-{hi}",
            "Decision_Motor": group["decision"].mode().iloc[0],
            "Solicitudes_Evaluadas": n,
            "Tasa_Aprobacion_Pct": round(float(approved) * 100, 2),
            "PD_Calibrada_Logit": round(float(pd_cal), 4),
            "PD_Observada": round(float(pd_obs), 4) if pd.notna(pd_obs) else None,
            "PSI_Banda": psi_band,
            "DTI_Promedio_Pct": round(float(group["ratio_dti_pct"].mean()), 2),
        })
    table = pd.DataFrame(rows)
    # KS acumulado por banda: separación entre buenos y malos hasta
    # el final de esa banda, en el orden de peor a mejor score. Se
    # asigna por etiqueta de banda, no por posición: una banda puede
    # venir vacía y no debe desplazar a las demás. Solo entran los
    # préstamos resueltos: un préstamo sin desenlace no es ni bueno
    # ni malo y no puede ordenar el KS.
    if "default_observado" in silver.columns:
        resolved = silver.dropna(subset=["default_observado"])
        y = resolved["default_observado"].to_numpy()
        order = np.argsort(resolved["score"].to_numpy())
        y_sorted = y[order]
        cum_bad = np.cumsum(y_sorted == 1) / max((y_sorted == 1).sum(), 1)
        cum_good = np.cumsum(y_sorted == 0) / max((y_sorted == 0).sum(), 1)
        ks_curve = np.abs(cum_bad - cum_good)
        sorted_scores = np.sort(resolved["score"].to_numpy())
        band_ends = {"01_Subprime_Critico": 550, "02_Subprime_Revision": 620,
                     "03_Near_Prime": 680, "04_Prime": 740, "05_Super_Prime": 851}
        ks_by_band = {}
        for banda, end in band_ends.items():
            c = int(np.searchsorted(sorted_scores, end))
            ks_by_band[banda] = round(float(ks_curve[max(c - 1, 0)]) if c > 0 else 0.0, 4)
        table["KS_Separacion_Acumulada"] = table["Banda_Score_FICO"].map(ks_by_band)
    return table


def gold_expected_loss_by_stage(silver: pd.DataFrame) -> pd.DataFrame:
    """Oro de provisiones: EAD y EL por stage IFRS 9.

    EAD aquí es el monto solicitado (la exposición al originar);
    EL es la del motor (PD efectiva x LGD x EAD). La suma de EL por
    stage es la provisión total de la cartera puntuada.
    """
    grouped = silver.groupby("ifrs9_stage").agg(
        creditos=("monto_solicitado", "size"),
        ead_mxn=("monto_solicitado", "sum"),
        el_mxn=("expected_loss_ecl_mxn", "sum"),
    ).reset_index()
    grouped["el_sobre_ead_pct"] = (
        grouped["el_mxn"] / grouped["ead_mxn"] * 100).round(2)
    return grouped.sort_values("ifrs9_stage")


def run_pipeline(bronze_path: str | Path,
                 engine: CreditScoringEngine | None = None) -> dict:
    """Bronce -> Plata -> Oro en una llamada. Devuelve las tres capas
    y los agregados de validación (si la Plata trae default
    observado)."""
    bronze = load_bronze(bronze_path)
    bronze = validate_bronze(bronze)
    silver = score_to_silver(bronze, engine)
    gold = {"score_band_table": gold_score_band_table(silver),
            "el_by_stage": gold_expected_loss_by_stage(silver)}
    if "default_observado" in silver.columns:
        gold["validation"] = gold_validation(silver)
    return {"bronze": bronze, "silver": silver, "gold": gold}
