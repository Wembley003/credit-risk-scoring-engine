"""
Valida el motor de scoreo y regenera los artefactos de resultados.

Qué hace, en orden:

1. Genera dos poblaciones sintéticas con semilla fija (desarrollo
   n=2000, semilla 42; producción n=1000, semilla 43, con un leve
   desplazamiento en ingreso y mora para que el PSI mida algo real).
2. Genera el default observado con un proceso SEPARADO del scorecard
   (un logit con los mismos conductores pero pesos distintos y ruido):
   el scorecard se evalúa contra algo que no conoce de memoria. Si
   los defaults se generaran con la propia PD del motor, el KS y el
   AUC serían altos por construcción y no medirían nada.
3. Corre el pipeline Bronce -> Plata -> Oro sobre ambas poblaciones.
4. Calcula KS, AUROC, Gini, IV por variable y PSI (desarrollo vs
   producción), y regenera la tabla estrella de BI con números
   reales.
5. Reconcilia la fórmula EL = PD x LGD x EAD contra la cartera
   compartida de 24 créditos de los proyectos hermanos (spark-etl /
   dashboard): si ese CSV está presente, la suma debe dar
   EAD $17,955,000 y EL $358,595.00.

Salidas:
- data/applicants_synthetic_seed42.csv (desarrollo, con default)
- data/applicants_production_seed43.csv (producción, con default)
- outputs/validation_results.json (todas las métricas)
- bi_powerbi_tableau/datasets_estrella/Fact_Scorecard_WoE_PSI_KS.csv

Uso: python -m scripts.run_validation   (desde la raíz del repo)

Todo lo que este script publica como "resultado" es sintético y va
etiquetado como tal en el README. Los únicos números reales del
repo son los casos de referencia Java (658/349/689/467/565/580) y
la reconciliación EL de la cartera compartida.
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
    run_pipeline,
)

SEED_DEV = 42
SEED_PROD = 43
N_DEV = 2000
N_PROD = 1000

# Cartera compartida de los proyectos hermanos (spark-etl, dashboard,
# agent-adk, azure-lake): 24 créditos, EAD $17,955,000, EL $358,595.
SHARED_PORTFOLIO = (
    ROOT.parent / "spark-credit-risk-etl" / "data" / "portfolio_sample.csv"
)


def generate_applicants(n: int, seed: int, shift: bool = False) -> pd.DataFrame:
    """Genera solicitudes sintéticas con distribuciones realistas.

    `shift=True` desplaza levemente la población (ingreso +10%, más
    mora): es la población de "producción" contra la que se mide el
    PSI. Nada aquí es un acreditado real.
    """
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=np.log(45000), sigma=0.55, size=n)
    if shift:
        income = income * 1.10
    income = np.clip(income, 8000, 300000)
    amount = np.clip(income * rng.uniform(1.5, 5.0, size=n), 20000, 500000)
    term = rng.choice([12, 18, 24, 36], size=n, p=[0.25, 0.20, 0.35, 0.20])
    debts = np.clip(income * rng.uniform(0.0, 0.25, size=n), 0, 40000)
    # Mora: la mayoría limpia, una cola en 30-89 y pocos en 90+.
    mora_roll = rng.uniform(size=n)
    mora = np.where(
        mora_roll < 0.78, 0,
        np.where(mora_roll < 0.93,
                 rng.integers(30, 90, size=n),
                 rng.integers(90, 180, size=n)),
    )
    if shift:
        mora = np.where((mora == 0) & (rng.uniform(size=n) < 0.05),
                        rng.integers(30, 90, size=n), mora)
    history = np.clip(rng.integers(0, 121, size=n), 0, 240)
    stability = np.clip(rng.integers(0, 121, size=n), 0, 240)
    lgd = np.clip(rng.normal(0.45, 0.08, size=n), 0.25, 0.70)
    pd_orig = np.clip(rng.normal(0.03, 0.01, size=n), 0.005, 0.08)

    df = pd.DataFrame({
        "ingreso_mensual_neto": np.round(income, 2),
        "monto_solicitado": np.round(amount, 2),
        "plazo_meses": term,
        "deudas_actuales_mensuales": np.round(debts, 2),
        "max_dias_mora_historica": mora,
        "antiguedad_crediticia_meses": history,
        "estabilidad_laboral_meses": stability,
        "lgd_severidad": np.round(lgd, 4),
        "pd_originacion": np.round(pd_orig, 4),
    })

    # Default observado: proceso generador SEPARADO del scorecard.
    # Usa los mismos conductores (DTI, mora, historial, estabilidad)
    # pero con pesos distintos y ruido gaussiano, así el KS/AUC
    # miden discriminación real y no memoria del propio modelo.
    engine = CreditScoringEngine()
    monthly_payment = df["monto_solicitado"] * (0.35 / 12) / (
        1 - (1 + 0.35 / 12) ** (-df["plazo_meses"]))
    dti = (df["deudas_actuales_mensuales"] + monthly_payment) / df["ingreso_mensual_neto"]
    true_logit = (
        -2.3
        + 2.2 * dti
        + 0.018 * np.clip(df["max_dias_mora_historica"], 0, 120)
        - 0.006 * df["antiguedad_crediticia_meses"]
        - 0.005 * df["estabilidad_laboral_meses"]
        + rng.normal(0, 0.6, size=n)
    )
    true_pd = 1.0 / (1.0 + np.exp(-true_logit))
    df["default_observado"] = (rng.uniform(size=n) < true_pd).astype(int)
    df["pd_verdadera_generadora"] = np.round(true_pd, 4)
    return df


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
    data_dir = ROOT / "data"
    outputs_dir = ROOT / "outputs"
    bi_dir = ROOT / "bi_powerbi_tableau" / "datasets_estrella"
    data_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)
    bi_dir.mkdir(parents=True, exist_ok=True)

    dev = generate_applicants(N_DEV, SEED_DEV)
    prod = generate_applicants(N_PROD, SEED_PROD, shift=True)
    dev_path = data_dir / "applicants_synthetic_seed42.csv"
    prod_path = data_dir / "applicants_production_seed43.csv"
    dev.to_csv(dev_path, index=False)
    prod.to_csv(prod_path, index=False)

    dev_run = run_pipeline(dev_path)
    prod_run = run_pipeline(prod_path)
    silver_dev = dev_run["silver"]
    silver_prod = prod_run["silver"]

    validation = gold_validation(silver_dev)
    # PSI en el sentido habitual: desarrollo como esperado,
    # producción como actual.
    psi = CreditScoringEngine.compute_psi(
        silver_dev["score"].to_numpy(), silver_prod["score"].to_numpy())
    validation["psi"] = psi

    band_table = gold_score_band_table(silver_prod, reference_silver=silver_dev)
    band_path = bi_dir / "Fact_Scorecard_WoE_PSI_KS.csv"
    band_table.to_csv(band_path, index=False)

    el_by_stage = gold_expected_loss_by_stage(silver_dev)
    results = {
        "semilla_desarrollo": SEED_DEV,
        "n_desarrollo": N_DEV,
        "semilla_produccion": SEED_PROD,
        "n_produccion": N_PROD,
        "nota": ("Poblaciones SINTETICAS. El default observado se genera "
                 "con un logit separado del scorecard (ver docstring)."),
        "tasa_default_observada_desarrollo_pct": round(
            float(dev["default_observado"].mean() * 100), 2),
        "tasa_default_observada_produccion_pct": round(
            float(prod["default_observado"].mean() * 100), 2),
        "ks_auroc_gini_desarrollo": validation["ks_auroc_gini"],
        "iv_por_variable_desarrollo": validation["iv_por_variable"],
        "psi_desarrollo_vs_produccion": psi,
        "score_rango_desarrollo": [int(silver_dev["score"].min()),
                                   int(silver_dev["score"].max())],
        "score_media_desarrollo": round(float(silver_dev["score"].mean()), 1),
        "pd_media_calibrada_desarrollo_pct": round(
            float(silver_dev["probabilidad_default_12m_pct"].mean()), 2),
        "el_total_desarrollo_mxn": round(
            float(silver_dev["expected_loss_ecl_mxn"].sum()), 2),
        "ead_total_desarrollo_mxn": round(
            float(silver_dev["monto_solicitado"].sum()), 2),
        "el_por_stage_desarrollo_mxn": el_by_stage.to_dict(orient="records"),
        "decisiones_desarrollo": silver_dev["decision"].value_counts().to_dict(),
        "tabla_bandas_produccion": band_table.to_dict(orient="records"),
        "reconciliacion_cartera_compartida_24_creditos": reconcile_shared_portfolio(),
    }
    out_path = outputs_dir / "validation_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


if __name__ == "__main__":
    main()
