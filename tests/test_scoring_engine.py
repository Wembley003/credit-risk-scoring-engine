"""
Tests del motor de scoreo.

Dos familias:

1. Paridad Java: los seis casos de referencia de
   `ScoringServiceTest.java` del API `credit-risk-scoring-api-java`
   (commit 305c0a68, recalibrado el 4 dic 2026 sobre LendingClub
   real), con los números exactos que ese servicio verificó en vivo
   (623/315/655/433/531/545, rango 300-655, batch [623, 315]).
   Si el Python y el Java discrepan en un decimal, estos tests lo
   cazan. Son la prueba de que el gemelo Python y el gemelo Java
   son el mismo motor. Los puntajes viejos de la calibración
   sintética (658/349/689/467/565/580) quedaron retirados: cada
   score bajó 34.25 puntos al mover el intercepto de -1.8 a
   -1.2069.

2. Gobernanza: KS/AUROC/Gini y PSI sobre datos construidos y sobre
   la cartera real de LendingClub del repo (50,000 préstamos), y
   WoE/IV por variable.

Los casos A-F usan los inputs exactos de los tests Java.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.credit_scoring_engine import CreditScoringEngine, _round2, _round_half_up

# -- casos de referencia Java (inputs exactos de ScoringServiceTest) -----

CASE_A = {
    "ingreso_mensual_neto": 58000, "monto_solicitado": 180000, "plazo_meses": 24,
    "deudas_actuales_mensuales": 6500, "max_dias_mora_historica": 0,
    "antiguedad_crediticia_meses": 48, "estabilidad_laboral_meses": 30,
}
CASE_B = {
    "ingreso_mensual_neto": 30000, "monto_solicitado": 100000, "plazo_meses": 12,
    "deudas_actuales_mensuales": 5000, "max_dias_mora_historica": 120,
    "antiguedad_crediticia_meses": 6, "estabilidad_laboral_meses": 3,
}
CASE_C = {
    "ingreso_mensual_neto": 90000, "monto_solicitado": 120000, "plazo_meses": 12,
    "deudas_actuales_mensuales": 2000, "max_dias_mora_historica": 0,
    "antiguedad_crediticia_meses": 60, "estabilidad_laboral_meses": 48,
}
CASE_D = {
    "ingreso_mensual_neto": 40000, "monto_solicitado": 200000, "plazo_meses": 36,
    "deudas_actuales_mensuales": 8000, "max_dias_mora_historica": 45,
    "antiguedad_crediticia_meses": 24, "estabilidad_laboral_meses": 12,
    "lgd_severidad": 0.5, "pd_originacion": 0.02,
}
CASE_E = {
    "ingreso_mensual_neto": 50000, "monto_solicitado": 150000, "plazo_meses": 18,
    "deudas_actuales_mensuales": 10000, "max_dias_mora_historica": 0,
    "antiguedad_crediticia_meses": 18, "estabilidad_laboral_meses": 10,
}
CASE_F = {
    "ingreso_mensual_neto": 20000, "monto_solicitado": 150000, "plazo_meses": 24,
    "deudas_actuales_mensuales": 8000, "max_dias_mora_historica": 0,
    "antiguedad_crediticia_meses": 48, "estabilidad_laboral_meses": 36,
}


def test_java_parity_case_a_reference_application():
    # La PD (6.26%) es 2.09x la PD de originación (3%), así que el
    # caso A cae en Stage 2 aunque no tenga mora: eso es SICR.
    res = CreditScoringEngine().evaluate_applicant(CASE_A)
    assert res["score"] == 623
    assert res["probabilidad_default_12m_pct"] == 6.26
    assert res["ifrs9_stage"] == "STAGE_2_LIFETIME_SICR"
    assert res["expected_loss_ecl_mxn"] == 9818.83
    assert res["decision"] == "APROBADO_CONDICIONADO"
    assert res["cuota_mensual_estimada"] == 10533.35
    assert res["ratio_dti_pct"] == 29.37
    assert res["monto_maximo_sugerido"] == 180000.0


def test_java_parity_case_b_severe_delinquency_is_stage3():
    res = CreditScoringEngine().evaluate_applicant(CASE_B)
    assert res["score"] == 315
    assert res["probabilidad_default_12m_pct"] == 93.36
    assert res["ifrs9_stage"] == "STAGE_3_DEFAULT"
    assert res["expected_loss_ecl_mxn"] == 45000.0
    assert res["decision"] == "RECHAZADO"
    assert res["cuota_mensual_estimada"] == 9996.30
    assert res["ratio_dti_pct"] == 49.99
    assert res["monto_maximo_sugerido"] == 0.0


def test_java_parity_case_c_strong_profile_conditionally_approved():
    # Perfil fuerte, 655, pero el tier automático empieza en 680 y
    # el mejor score alcanzable es 655: ni el mejor perfil se
    # auto-aprueba con esta calibración. Bajar el umbral para
    # recuperar el tier sería aprobar créditos más riesgosos con
    # el mismo sello.
    res = CreditScoringEngine().evaluate_applicant(CASE_C)
    assert res["score"] == 655
    assert res["probabilidad_default_12m_pct"] == 3.71
    assert res["ifrs9_stage"] == "STAGE_1_PERFORMING_12M"
    assert res["expected_loss_ecl_mxn"] == 2002.31
    assert res["decision"] == "APROBADO_CONDICIONADO"
    assert res["cuota_mensual_estimada"] == 11995.56
    assert res["ratio_dti_pct"] == 15.55
    assert res["monto_maximo_sugerido"] == 120000.0


def test_java_parity_case_d_sicr_moves_to_stage2_with_lifetime_pd():
    res = CreditScoringEngine().evaluate_applicant(CASE_D)
    assert res["score"] == 433
    assert res["probabilidad_default_12m_pct"] == 64.41
    assert res["ifrs9_stage"] == "STAGE_2_LIFETIME_SICR"
    assert res["expected_loss_ecl_mxn"] == 95491.09
    assert res["decision"] == "RECHAZADO"
    assert res["cuota_mensual_estimada"] == 9047.21
    assert res["ratio_dti_pct"] == 42.62


def test_java_parity_case_e_middle_profile_manual_review():
    res = CreditScoringEngine().evaluate_applicant(CASE_E)
    assert res["score"] == 531
    assert res["probabilidad_default_12m_pct"] == 24.84
    assert res["ifrs9_stage"] == "STAGE_2_LIFETIME_SICR"
    assert res["expected_loss_ecl_mxn"] == 23521.42
    assert res["decision"] == "REVISION_MANUAL"
    assert res["cuota_mensual_estimada"] == 10829.61
    assert res["ratio_dti_pct"] == 41.66
    assert res["monto_maximo_sugerido"] == 112500.0


def test_java_parity_case_f_dti_veto_rejects_regardless_of_score():
    res = CreditScoringEngine().evaluate_applicant(CASE_F)
    assert res["score"] == 545
    assert res["probabilidad_default_12m_pct"] == 20.47
    assert res["ifrs9_stage"] == "STAGE_2_LIFETIME_SICR"
    assert res["expected_loss_ecl_mxn"] == 24810.90
    assert res["ratio_dti_pct"] == 83.89
    assert res["decision"] == "RECHAZADO"
    assert res["monto_maximo_sugerido"] == 0.0


def test_java_parity_batch_scores_in_order():
    results = CreditScoringEngine().score_batch([CASE_A, CASE_B])
    assert len(results) == 2
    assert [r["score"] for r in results] == [623, 315]


def test_java_parity_score_range_is_300_to_655():
    # Los pesos acotan el logit entre -3.2569 (mejor evidencia) y
    # +3.2931 (peor): en la regla 600-a-10:1, PDO 40, eso es 655 y
    # 300 — el peor perfil choca con el riel de 300. Los rieles
    # 300 y 850 son guardarraíles para futuras recalibraciones,
    # no scores que esta calibración alcance por arriba.
    engine = CreditScoringEngine()
    best = engine.evaluate_applicant({
        "ingreso_mensual_neto": 500000, "monto_solicitado": 10000,
        "plazo_meses": 12, "deudas_actuales_mensuales": 0,
        "max_dias_mora_historica": 0, "antiguedad_crediticia_meses": 120,
        "estabilidad_laboral_meses": 120})
    worst = engine.evaluate_applicant({
        "ingreso_mensual_neto": 5000, "monto_solicitado": 500000,
        "plazo_meses": 12, "deudas_actuales_mensuales": 20000,
        "max_dias_mora_historica": 365, "antiguedad_crediticia_meses": 0,
        "estabilidad_laboral_meses": 0})
    assert best["score"] == 655
    assert best["probabilidad_default_12m_pct"] == 3.71
    assert best["expected_loss_ecl_mxn"] == 166.86
    assert worst["score"] == 300
    assert worst["probabilidad_default_12m_pct"] == 96.42
    assert worst["expected_loss_ecl_mxn"] == 225000.0
    assert 300 <= best["score"] <= 850
    assert 300 <= worst["score"] <= 850


def test_java_parity_omitted_lgd_and_pd_use_calibrated_defaults():
    engine = CreditScoringEngine()
    with_defaults = engine.evaluate_applicant(CASE_A)
    explicit = engine.evaluate_applicant({**CASE_A,
                                          "lgd_severidad": 0.45,
                                          "pd_originacion": 0.03})
    assert with_defaults["score"] == explicit["score"]
    assert with_defaults["expected_loss_ecl_mxn"] == explicit["expected_loss_ecl_mxn"]


def test_rounding_matches_java_math_round_half_up():
    # Python round() es bancario (mitad al par); Java Math.round es
    # mitad hacia arriba. El motor usa mitad hacia arriba.
    assert _round2(0.125) == 0.13
    assert _round_half_up(2.5) == 3
    assert _round_half_up(348.5) == 349


def test_no_profile_reaches_auto_approval():
    # El mejor perfil posible puntúa 655 y el tier automático
    # empieza en 680: con esta calibración la aprobación
    # automática no existe. El perfil prime queda condicionado.
    engine = CreditScoringEngine()
    prime = {
        "ingreso_mensual_neto": 65000,
        "monto_solicitado": 120000,
        "plazo_meses": 24,
        "deudas_actuales_mensuales": 4000,
        "max_dias_mora_historica": 0,
        "antiguedad_crediticia_meses": 60,
        "estabilidad_laboral_meses": 36,
    }
    res = engine.evaluate_applicant(prime)
    assert res["score"] == 655
    assert 300 <= res["score"] < 680
    assert res["decision"] == "APROBADO_CONDICIONADO"
    assert res["ifrs9_stage"] == "STAGE_1_PERFORMING_12M"


def test_ifrs9_stage3_and_rejection_on_90dpd():
    engine = CreditScoringEngine()
    subprime = {
        "ingreso_mensual_neto": 20000,
        "monto_solicitado": 150000,
        "plazo_meses": 12,
        "deudas_actuales_mensuales": 8000,
        "max_dias_mora_historica": 120,
        "antiguedad_crediticia_meses": 6,
        "estabilidad_laboral_meses": 3,
    }
    res = engine.evaluate_applicant(subprime)
    assert res["decision"] == "RECHAZADO"
    assert res["ifrs9_stage"] == "STAGE_3_DEFAULT"
    assert res["monto_maximo_sugerido"] == 0.0


def test_ks_gini_and_psi_metrics_on_constructed_data():
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 400 + [1] * 100)
    pd_scores = np.concatenate([rng.uniform(0.01, 0.15, 400), rng.uniform(0.12, 0.65, 100)])
    metrics = CreditScoringEngine.compute_ks_and_gini(y_true, pd_scores)
    assert metrics["ks_statistic"] > 0.50
    assert metrics["auroc"] > 0.80
    base_scores = rng.normal(640, 45, 1000)
    prod_scores_stable = rng.normal(638, 46, 1000)
    psi_res = CreditScoringEngine.compute_psi(base_scores, prod_scores_stable)
    assert psi_res["psi"] < 0.10
    assert psi_res["drift_status"] == "STABLE_NO_DRIFT"


def test_woe_iv_on_real_lendingclub_population():
    # Cartera REAL del repo (LendingClub, 49,023 resueltos). El
    # DTI es la única variable del motor con señal media
    # (IV 0.1016); el proxy de mora apenas separa (IV 0.0045,
    # igual que el análisis WoE independiente del API Java: las
    # tasas de default por mora son 19.03% / 21.14% / 21.35%,
    # casi planas), y antigüedad y estabilidad son débiles. El
    # motor ordena poco (AUROC 0.56): la señal vive en el score
    # de buró, que este motor no recibe como entrada.
    import pathlib
    path = pathlib.Path(__file__).resolve().parent.parent / "data" / "lendingclub_applicants.csv"
    df = pd.read_csv(path)
    df = df[df["default_observado"].notna()].copy()
    engine = CreditScoringEngine()
    silver = pd.DataFrame([engine.evaluate_applicant(r) for r in df.to_dict(orient="records")])
    silver["default_observado"] = df["default_observado"].to_numpy()
    silver["max_dias_mora_historica"] = df["max_dias_mora_historica"].to_numpy()
    silver["antiguedad_crediticia_meses"] = df["antiguedad_crediticia_meses"].to_numpy()
    silver["estabilidad_laboral_meses"] = df["estabilidad_laboral_meses"].to_numpy()
    _, iv_dti = engine.compute_woe_iv(silver, "ratio_dti_pct", "default_observado")
    _, iv_mora = engine.compute_woe_iv(silver, "max_dias_mora_historica", "default_observado")
    _, iv_hist = engine.compute_woe_iv(silver, "antiguedad_crediticia_meses", "default_observado")
    _, iv_stab = engine.compute_woe_iv(silver, "estabilidad_laboral_meses", "default_observado")
    assert iv_dti > 0.10
    assert iv_dti > iv_hist > iv_stab
    assert iv_mora < 0.02
    assert iv_dti > iv_mora


def test_validation_metrics_on_real_population_match_report():
    # Los números del README salen de aquí: KS 0.0970, AUROC
    # 0.5606, Gini 0.1211, PSI 0.0572, default observado 19.41%
    # (50k) y PD media predicha 19.15%. Bandas anchas a propósito:
    # el test caza que la validación se rompa, no el cuarto decimal.
    import json
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    report = json.loads((root / "outputs" / "validation_results.json").read_text())
    metrics = report["ks_auroc_gini_resueltos"]
    assert 0.05 < metrics["ks_statistic"] < 0.20
    assert 0.50 < metrics["auroc"] < 0.65
    assert abs(metrics["gini_coefficient"] - (2 * metrics["auroc"] - 1)) < 0.001
    assert report["psi_desarrollo_vs_produccion"]["psi"] < 0.10
    assert report["psi_desarrollo_vs_produccion"]["drift_status"] == "STABLE_NO_DRIFT"
    assert report["tasa_default_observada_50k_pct"] == 19.41
    assert report["tasa_default_observada_resueltos_pct"] == 19.79
    assert report["pd_media_predicha_50k_pct"] == 19.15
    assert report["lgd"]["lgd_primaria"] == 0.4626
    assert report["lgd"]["perdida_realizada_mxn"] == 69132969.8
    assert report["n_total"] == 50000
    assert report["n_resueltos"] == 49023
