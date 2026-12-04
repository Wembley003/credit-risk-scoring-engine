"""
Tests del pipeline Bronce -> Plata -> Oro.

La Plata se puntúa con el motor; el Oro agrega. Estos tests
comprueban que cada capa hace solo su trabajo: el Bronce se valida
sin modificarse, la Plata trae una fila por solicitud con todas las
salidas del motor, y el Oro cuadra (la EL por stage suma la EL
total, la tabla de bandas suma las solicitudes).
"""

import pathlib

import pandas as pd
import pytest

from src.credit_scoring_engine import CreditScoringEngine
from src.scoring_pipeline import (
    gold_expected_loss_by_stage,
    gold_score_band_table,
    gold_validation,
    load_bronze,
    run_pipeline,
    score_to_silver,
    validate_bronze,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
BRONZE_CSV = ROOT / "data" / "lendingclub_applicants.csv"
SHARED_PORTFOLIO = (
    ROOT.parent / "spark-credit-risk-etl" / "data" / "portfolio_sample.csv"
)


def test_validate_bronze_rejects_missing_columns_and_bad_values():
    df = pd.DataFrame([{"ingreso_mensual_neto": 50000}])
    with pytest.raises(ValueError, match="Columnas faltantes"):
        validate_bronze(df)
    bad_income = pd.DataFrame([{
        "ingreso_mensual_neto": -1000, "monto_solicitado": 100000,
        "plazo_meses": 12, "deudas_actuales_mensuales": 0,
        "max_dias_mora_historica": 0, "antiguedad_crediticia_meses": 12,
        "estabilidad_laboral_meses": 12}])
    with pytest.raises(ValueError, match="negativo"):
        validate_bronze(bad_income)


def test_validate_bronze_accepts_zero_income():
    # LendingClub registra annual_inc = 0 en 13 préstamos (ingreso
    # no declarado): el Bronce los acepta y el motor los tasa con
    # DTI 1.0. Un ingreso cero no es un dato roto.
    df = pd.DataFrame([{
        "ingreso_mensual_neto": 0, "monto_solicitado": 100000,
        "plazo_meses": 12, "deudas_actuales_mensuales": 0,
        "max_dias_mora_historica": 0, "antiguedad_crediticia_meses": 12,
        "estabilidad_laboral_meses": 12}])
    assert len(validate_bronze(df)) == 1
    silver = score_to_silver(validate_bronze(df))
    assert silver["ratio_dti_pct"].iloc[0] == 100.0


def test_score_to_silver_scores_every_row_once():
    bronze = validate_bronze(load_bronze(BRONZE_CSV).head(50))
    silver = score_to_silver(bronze)
    assert len(silver) == 50
    for col in ("score", "probabilidad_default_12m_pct", "ifrs9_stage",
                "expected_loss_ecl_mxn", "decision", "ratio_dti_pct",
                "cuota_mensual_estimada", "monto_maximo_sugerido"):
        assert col in silver.columns
    assert silver["score"].between(300, 850).all()
    assert set(silver["ifrs9_stage"]) <= {
        "STAGE_1_PERFORMING_12M", "STAGE_2_LIFETIME_SICR", "STAGE_3_DEFAULT"}


def test_gold_el_by_stage_sums_to_total_el():
    out = run_pipeline(BRONZE_CSV)
    silver = out["silver"]
    el_by_stage = out["gold"]["el_by_stage"]
    assert abs(el_by_stage["el_mxn"].sum()
               - silver["expected_loss_ecl_mxn"].sum()) < 1.0
    assert el_by_stage["creditos"].sum() == len(silver)
    assert el_by_stage["ead_mxn"].sum() == pytest.approx(
        silver["monto_solicitado"].sum(), rel=1e-9)


def test_gold_score_band_table_sums_applications():
    out = run_pipeline(BRONZE_CSV)
    table = out["gold"]["score_band_table"]
    assert table["Solicitudes_Evaluadas"].sum() == len(out["silver"])
    # La PD calibrada cae al subir de banda: el score ordena.
    assert table.sort_values("Banda_Score_FICO")["PD_Calibrada_Logit"].is_monotonic_decreasing


def test_gold_validation_returns_ks_gini_and_iv():
    # Cartera real: el motor ordena poco (KS 0.0970, AUROC 0.5606)
    # y el DTI es la única variable con IV medio (0.1016). Las
    # bandas son anchas a propósito: el test caza que la
    # validación se rompa, no el cuarto decimal.
    out = run_pipeline(BRONZE_CSV)
    validation = out["gold"]["validation"]
    assert 0.05 < validation["ks_auroc_gini"]["ks_statistic"] < 0.20
    assert 0.50 < validation["ks_auroc_gini"]["auroc"] < 0.65
    assert validation["iv_por_variable"]["ratio_dti_pct"] > 0.10
    assert validation["iv_por_variable"]["max_dias_mora_historica"] < 0.02


def test_el_formula_reconciles_with_shared_24_loan_portfolio():
    # EL = PD x LGD x EAD sobre la cartera compartida de los proyectos
    # hermanos (spark-etl / dashboard): EAD $17,955,000, EL $358,595.
    # La cartera vive fuera de este repo; si no está presente, el
    # test se salta en vez de inventar el número.
    if not SHARED_PORTFOLIO.exists():
        pytest.skip("cartera compartida no presente en este checkout")
    df = pd.read_csv(SHARED_PORTFOLIO)
    el = (df["ead"] * df["pd"] * df["lgd"]).sum()
    assert df["ead"].sum() == 17955000.0
    assert round(float(el), 2) == 358595.0
    # La misma aritmética que usa el motor, crédito por crédito
    # (caso A recalibrado: EL $9,818.83).
    engine = CreditScoringEngine()
    assert engine.evaluate_applicant({
        "ingreso_mensual_neto": 58000, "monto_solicitado": 180000,
        "plazo_meses": 24, "deudas_actuales_mensuales": 6500,
        "max_dias_mora_historica": 0, "antiguedad_crediticia_meses": 48,
        "estabilidad_laboral_meses": 30,
        "lgd_severidad": 0.45})["expected_loss_ecl_mxn"] == 9818.83
