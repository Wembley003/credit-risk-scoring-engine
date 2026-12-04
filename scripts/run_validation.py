"""
Valida el motor de scoreo sobre la cartera REAL de LendingClub y
regenera los artefactos de resultados.

Qué hace, en orden:

1. Lee el Bronce real (`data/lendingclub_applicants.csv`, 50,000
   préstamos mapeados por `scripts/build_bronze_lendingclub.py`).
   Nada sintético: las semillas 42/43 y el generador de defaults
   se retiraron con la migración (ver
   `docs/recalibration-2026-12-04.md`).
2. Corre el pipeline Bronce -> Plata -> Oro sobre los 50,000.
3. Valida sobre los 49,023 préstamos resueltos (Fully Paid vs
   Charged Off/Default; los 977 Late/En gracia no tienen desenlace
   y no entran en KS/AUROC/IV): KS, AUROC, Gini, IV por variable.
4. Mide la deriva temporal con PSI: desarrollo = originación
   2007–2014, producción = 2015–2018. La cartera se volvió más
   riesgosa con el tiempo (default 16.93% vs 21.38%), así que el
   PSI mide un cambio real de población, no un artefacto.
5. Reconcilia la calibración: PD media predicha contra default
   observado (la razón de ser de la recalibración a -1.2069), y
   la EL a 12 meses a LGD de contrato (0.45) y a LGD primaria
   (0.4626) contra la pérdida realizada y contra las EL publicadas
   por el ADK (por grado) y por portfolio-analytics (por
   segmento). La EL del motor por stage es la provisión IFRS 9
   (Stage 3 con PD efectiva 1.0, Stage 2 con PD lifetime): en esta
   cartera sobre-provisiona, porque el proxy de mora severa marca
   Stage 3 a préstamos cuyo default real es 21.35%. Eso se
   documenta en el README en vez de esconderse.
6. Regenera la tabla estrella de BI con números reales.

Salidas:
- outputs/validation_results.json (todas las métricas)
- bi_powerbi_tableau/datasets_estrella/Fact_Scorecard_WoE_PSI_KS.csv

Uso: python -m scripts.run_validation   (desde la raíz del repo)

Los números que este script publica son reales: 50,000 préstamos
de LendingClub, default observado 19.41%. La única cifra citada
de otro repo (no recomputada aquí) es la EL del ADK por grado y
la de portfolio-analytics por segmento, y se marcan como tales.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.credit_scoring_engine import CreditScoringEngine  # noqa: E402
from src.scoring_pipeline import (  # noqa: E402
    gold_expected_loss_by_stage,
    gold_score_band_table,
    gold_validation,
    load_bronze,
    score_to_silver,
    validate_bronze,
)

BRONZE_CSV = ROOT / "data" / "lendingclub_applicants.csv"

# Cartera compartida de los proyectos hermanos (spark-etl, dashboard,
# agent-adk, azure-lake): 24 créditos, EAD $17,955,000, EL $358,595.
SHARED_PORTFOLIO = (
    ROOT.parent / "spark-credit-risk-etl" / "data" / "portfolio_sample.csv"
)

# Corte temporal desarrollo/producción para el PSI. 2014 es el año
# que parte la cartera en dos mitades útiles (17,466 vs 31,557
# resueltos) y separa las vintages viejas de las nuevas.
CORTE_DESARROLLO = "2014-12"

# LGD primaria de la columna (ver docs/recalibration-2026-12-04.md):
# sum max(funded - total_pymnt, 0) / sum funded sobre incumplidos.
# Se recomputa desde el Bronce; el valor publicado es 0.4626.
LGD_PRIMARIA_PUBLICADA = 0.4626
# EL a 12 meses publicada por el ADK (por grado) y por
# portfolio-analytics (por segmento). Citadas, no recomputadas aquí.
EL_ADK_POR_GRADO_MXN = 67_720_539.36
EL_PORTFOLIO_ANALYTICS_POR_SEGMENTO_MXN = 67_645_508.69


def lgd_y_perdida(bronze: pd.DataFrame) -> dict:
    """LGD primaria y secundaria y pérdida realizada, desde el Bronce.

    Denominador explícito: el `funded_amnt` (aquí
    `monto_solicitado`) de los préstamos incumplidos, no de toda
    la cartera y no `out_prncp` — que vale cero en los castigados
    de este archivo y daría una LGD absurda.
    """
    inc = bronze[bronze["default_observado"] == 1]
    perdida = np.maximum(
        inc["monto_solicitado"] - inc["total_pymnt"], 0)
    lgd_primaria = float(perdida.sum() / inc["monto_solicitado"].sum())
    # Secundaria: solo la columna `recoveries` (post-castigo)
    # contra lo financiado. Ignora los ~$70M que los incumplidos
    # sí pagaron en cuotas antes del castigo.
    lgd_secundaria = float(
        1.0 - inc["recoveries"].sum() / inc["monto_solicitado"].sum())
    return {
        "n_incumplidos": int(len(inc)),
        "lgd_primaria": round(lgd_primaria, 4),
        "lgd_secundaria": round(lgd_secundaria, 4),
        "perdida_realizada_mxn": round(float(perdida.sum()), 2),
        "ead_incumplidos_mxn": round(float(inc["monto_solicitado"].sum()), 2),
    }


def el_12m(silver: pd.DataFrame, lgd: float) -> float:
    """EL a 12 meses, préstamo por préstamo: PD12m x LGD x EAD.

    No es la EL del motor por stage (que usa PD lifetime en Stage
    2 y PD 1.0 en Stage 3): es la EL a 12 meses comparable con la
    del ADK y con la pérdida realizada.
    """
    pd12 = silver["probabilidad_default_12m_pct"].to_numpy() / 100.0
    return round(float((pd12 * lgd * silver["monto_solicitado"]).sum()), 2)


def reconcile_shared_portfolio() -> dict | None:
    """EL = PD x LGD x EAD sobre la cartera compartida de 24 créditos.

    Devuelve None si el CSV no está presente (el repo es
    autocontenido sin él); en ese caso la reconciliación se omite,
    no se inventa.
    """
    if not SHARED_PORTFOLIO.exists():
        return None
    df = pd.read_csv(SHARED_PORTFOLIO)
    df["el"] = df["ead"] * df["pd"] * df["lgd"]
    by_segment = (
        df.groupby("segmento")
        .agg(creditos=("id_credito", "size"), ead=("ead", "sum"), el=("el", "sum"))
        .reset_index()
        .to_dict(orient="records")
    )
    return {
        "fuente": "spark-credit-risk-etl/data/portfolio_sample.csv (cartera compartida)",
        "creditos": int(len(df)),
        "ead_total_mxn": round(float(df["ead"].sum()), 2),
        "el_total_mxn": round(float(df["el"].sum()), 2),
        "por_segmento": [
            {"segmento": r["segmento"], "creditos": int(r["creditos"]),
             "ead_mxn": round(float(r["ead"]), 2),
             "el_mxn": round(float(r["el"]), 2)}
            for r in by_segment
        ],
    }


def main() -> dict:
    outputs_dir = ROOT / "outputs"
    bi_dir = ROOT / "bi_powerbi_tableau" / "datasets_estrella"
    outputs_dir.mkdir(exist_ok=True)
    bi_dir.mkdir(parents=True, exist_ok=True)

    bronze = validate_bronze(load_bronze(BRONZE_CSV))
    silver = score_to_silver(bronze)
    resolved = silver[silver["default_observado"].notna()].copy()

    # Desarrollo / producción por fecha de originación.
    dev = resolved[resolved["issue_d"] <= CORTE_DESARROLLO]
    prod = resolved[resolved["issue_d"] > CORTE_DESARROLLO]

    validation = gold_validation(resolved)
    psi = CreditScoringEngine.compute_psi(
        dev["score"].to_numpy(), prod["score"].to_numpy())
    validation["psi"] = psi

    band_table = gold_score_band_table(prod, reference_silver=dev)
    band_path = bi_dir / "Fact_Scorecard_WoE_PSI_KS.csv"
    band_table.to_csv(band_path, index=False)

    el_by_stage = gold_expected_loss_by_stage(resolved)
    lgd = lgd_y_perdida(bronze)

    results = {
        "fuente": ("LendingClub, Hugging Face zyplai/stabilization-uplift, "
                   "lending_club/train.parquet (50,000 préstamos, "
                   "issue_d 2007-07 a 2018-03)"),
        "sha256_parquet": ("5780cb1819e822325946db81ad2280e6bbab92c1c0412e9"
                           "ac4d5f234d4eb69ab"),
        "descarga": "2026-12-04",
        "n_total": int(len(bronze)),
        "n_resueltos": int(len(resolved)),
        "n_sin_resolver_late_gracia": int(bronze["default_observado"].isna().sum()),
        "nota": ("Cartera REAL. Default = Charged Off / Default / "
                 "policy Charged Off. Sin resolver (Late / En gracia) "
                 "excluidos de KS/AUROC/IV."),
        "tasa_default_observada_50k_pct": round(
            float((bronze["default_observado"] == 1).mean() * 100), 2),
        "tasa_default_observada_resueltos_pct": round(
            float(resolved["default_observado"].mean() * 100), 2),
        "pd_media_predicha_50k_pct": round(
            float(silver["probabilidad_default_12m_pct"].mean()), 2),
        "pd_media_predicha_resueltos_pct": round(
            float(resolved["probabilidad_default_12m_pct"].mean()), 2),
        "ks_auroc_gini_resueltos": validation["ks_auroc_gini"],
        "iv_por_variable_resueltos": validation["iv_por_variable"],
        "psi_desarrollo_vs_produccion": psi,
        "n_desarrollo_2007_2014": int(len(dev)),
        "n_produccion_2015_2018": int(len(prod)),
        "tasa_default_desarrollo_pct": round(
            float(dev["default_observado"].mean() * 100), 2),
        "tasa_default_produccion_pct": round(
            float(prod["default_observado"].mean() * 100), 2),
        "score_rango_50k": [int(silver["score"].min()),
                            int(silver["score"].max())],
        "score_media_50k": round(float(silver["score"].mean()), 1),
        "el_12m_lgd_contrato_0_45_50k_mxn": el_12m(silver, 0.45),
        "el_12m_lgd_primaria_50k_mxn": el_12m(silver, LGD_PRIMARIA_PUBLICADA),
        "el_12m_lgd_primaria_resueltos_mxn": el_12m(
            resolved, LGD_PRIMARIA_PUBLICADA),
        "el_adk_por_grado_mxn_citada": EL_ADK_POR_GRADO_MXN,
        "el_portfolio_analytics_por_segmento_mxn_citada": (
            EL_PORTFOLIO_ANALYTICS_POR_SEGMENTO_MXN),
        "lgd": lgd,
        "el_total_motor_por_stage_resueltos_mxn": round(
            float(resolved["expected_loss_ecl_mxn"].sum()), 2),
        "ead_total_resueltos_mxn": round(
            float(resolved["monto_solicitado"].sum()), 2),
        "el_por_stage_resueltos_mxn": el_by_stage.to_dict(orient="records"),
        "decisiones_50k": silver["decision"].value_counts().to_dict(),
        "stages_50k": silver["ifrs9_stage"].value_counts().to_dict(),
        "tabla_bandas_produccion": band_table.to_dict(orient="records"),
        "reconciliacion_cartera_compartida_24_creditos": reconcile_shared_portfolio(),
    }
    out_path = outputs_dir / "validation_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


if __name__ == "__main__":
    main()
