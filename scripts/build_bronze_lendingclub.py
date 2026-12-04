"""
Construye el Bronce real: 50,000 préstamos de LendingClub mapeados a
las entradas del motor de scoreo.

Fuente: Hugging Face `zyplai/stabilization-uplift`,
`lending_club/train.parquet` — subconjunto documentado de los datos
originales de LendingClub (préstamos personales sin garantía,
`issue_d` 2007-07 a 2018-03). Descargado el 4 dic 2026. El script
verifica el SHA-256 del parquet antes de leerlo: si el archivo no
es el verificado, no construye nada. El parquet NO vive en este
repo; lo que se versiona es el CSV mapeado que este script produce
(`data/lendingclub_applicants.csv`).

El mapeo, variable por variable — cada préstamo real trae lo que
trae, y lo que no trae se aproxima con un proxy documentado, no se
inventa:

- ingreso_mensual_neto = annual_inc / 12. Un salario anual es un
  flujo; el motor presupuesta por mes, así que se divide entre 12.
- monto_solicitado = funded_amnt. Es la exposición al originar
  (EAD): lo que el prestamista puso sobre la mesa, no lo que el
  acreditado pidió (loan_amnt) — en LendingClub casi siempre
  coinciden, pero el dinero en riesgo es el financiado.
- plazo_meses = term (" 36 months" / " 60 months").
- deudas_actuales_mensuales = dti x ingreso mensual. El `dti` de
  LendingClub ya es pagos mensuales de deuda / ingreso mensual
  (sin hipoteca y sin el préstamo que se pide), así que es
  exactamente la deuda preexistente que el motor necesita. El DTI
  del motor suma además la cuota nueva: dti + cuota/ingreso.
  13 préstamos traen `dti` nulo: se imputa la mediana (17.6%) y
  se cuenta cuántos fueron, en vez de tirarlos en silencio.
- max_dias_mora_historica: el archivo no trae un historial de días
  de mora por acreditado, así que se usa el rastro que deja la
  mora en el buró: 120 días si `num_accts_ever_120_pd >= 1`
  (alguna cuenta llegó a 120+ días: mora severa), 45 días si
  `delinq_2yrs >= 1` o `num_tl_30dpd >= 1` (mora leve en los
  últimos 2 años), 0 en otro caso. Es un proxy grueso — el propio
  apéndice de la recalibración del API Java lo dice — pero es el
  rastro observable, y el test de paridad lo usa tal cual.
- antiguedad_crediticia_meses: meses entre `earliest_cr_line` y
  `issue_d`. Es la edad del historial, medida en el momento en
  que se originó el préstamo, no hoy.
- estabilidad_laboral_meses = emp_length_int x 12. `emp_length`
  viene en años (0.5 = "< 1 año", 10 = "10+ años"); el motor
  piensa en meses.
- default_observado: 1 si `loan_status` es Charged Off, Default o
  "Does not meet the credit policy. Status:Charged Off" (un
  castigo es un castigo, diga lo que diga la nota); 0 si Fully
  Paid (incluida la nota de política); vacío si Late (16-30 /
  31-120 días) o In Grace Period: esos préstamos siguen vivos y
  su desenlace aún no se conoce, así que no son ni buenos ni
  malos para la validación. La misma definición que
  `credit-risk-portfolio-analytics` y el API Java.

Columnas de auditoría que viajan en el Bronce para no perder el
rastro: `loan_id` (fila del parquet, no un id de LendingClub),
`issue_d`, `grade`, `fico_range_low`, `total_pymnt` y `recoveries`
(con ellas se recomputan la LGD primaria y la pérdida realizada
sin volver al parquet).

Uso: python -m scripts.build_bronze_lendingclub [--parquet RUTA]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_PARQUET = Path(
    "/home/hatch/workspace/real-data/fannie-mae/"
    "lendingclub-zyplai-train.parquet"
)
EXPECTED_SHA256 = (
    "5780cb1819e822325946db81ad2280e6bbab92c1c0412e9ac4d5f234d4eb69ab"
)
EXPECTED_ROWS = 50_000

SOURCE_URL = (
    "https://huggingface.co/datasets/zyplai/stabilization-uplift/"
    "resolve/main/lending_club/train.parquet"
)

DEFAULT_STATUSES = (
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
)
PAID_STATUSES = (
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mora_proxy(df: pd.DataFrame) -> pd.Series:
    """Proxy de días de mora histórica (ver docstring del módulo).

    Severa (120) si alguna cuenta llegó a 120+ días; leve (45) si
    hubo morosidad en los últimos 2 años; limpia (0) en otro caso.
    """
    severe = df["num_accts_ever_120_pd"] >= 1
    mild = (df["delinq_2yrs"] >= 1) | (df["num_tl_30dpd"] >= 1)
    return pd.Series(
        np.select([severe, mild], [120, 45], default=0),
        index=df.index,
    )


def build_bronze(parquet_path: Path) -> pd.DataFrame:
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Parquet no encontrado: {parquet_path}. Descárgalo de "
            f"{SOURCE_URL} (ver docs/recalibration-2026-12-04.md)."
        )
    digest = sha256_of(parquet_path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"SHA-256 del parquet no coincide: {digest} "
            f"(esperado {EXPECTED_SHA256}). No se construye el Bronce "
            "con un archivo distinto al verificado."
        )
    df = pd.read_parquet(parquet_path)
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"El parquet trae {len(df)} filas, se esperaban "
            f"{EXPECTED_ROWS}. No se construye el Bronce."
        )

    monthly_income = df["annual_inc"] / 12.0
    dti = df["dti"].copy()
    n_dti_missing = int(dti.isna().sum())
    if n_dti_missing:
        # 13 préstamos sin DTI: imputar la mediana y contarlo.
        # Tirarlos sesgaría la cartera; inventarles un DTI
        # individual sería peor. La mediana es el valor neutro.
        dti = dti.fillna(dti.median())

    earliest = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
    issue = pd.to_datetime(df["issue_d"])
    history_months = (
        (issue.dt.year - earliest.dt.year) * 12
        + (issue.dt.month - earliest.dt.month)
    )
    n_negative_history = int((history_months < 0).sum())
    history_months = history_months.clip(lower=0)

    default = pd.Series(pd.NA, index=df.index, dtype="Int64")
    default[df["loan_status"].isin(DEFAULT_STATUSES)] = 1
    default[df["loan_status"].isin(PAID_STATUSES)] = 0

    bronze = pd.DataFrame({
        "loan_id": df.index.astype(int),
        "issue_d": issue.dt.strftime("%Y-%m"),
        "grade": df["grade"],
        "fico_range_low": df["fico_range_low"].astype(int),
        "ingreso_mensual_neto": monthly_income.round(2),
        "monto_solicitado": df["funded_amnt"].round(2),
        "plazo_meses": df["term"].str.extract(r"(\d+)")[0].astype(int),
        "deudas_actuales_mensuales": (dti / 100.0 * monthly_income).round(2),
        "max_dias_mora_historica": mora_proxy(df).astype(int),
        "antiguedad_crediticia_meses": history_months.astype(int),
        "estabilidad_laboral_meses": (df["emp_length_int"] * 12).astype(int),
        "loan_status": df["loan_status"],
        "default_observado": default,
        "total_pymnt": df["total_pymnt"].round(2),
        "recoveries": df["recoveries"].round(2),
    })
    bronze.attrs["n_dti_imputado_mediana"] = n_dti_missing
    bronze.attrs["n_antiguedad_negativa_a_cero"] = n_negative_history
    return bronze


def main() -> Path:
    parser = argparse.ArgumentParser(
        description="Construye data/lendingclub_applicants.csv "
                    "desde el parquet verificado de LendingClub.")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--salida", type=Path,
                        default=ROOT / "data" / "lendingclub_applicants.csv")
    args = parser.parse_args()

    bronze = build_bronze(args.parquet)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    bronze.to_csv(args.salida, index=False)

    n_default = int((bronze["default_observado"] == 1).sum())
    n_paid = int((bronze["default_observado"] == 0).sum())
    n_open = int(bronze["default_observado"].isna().sum())
    print(f"Bronce escrito: {args.salida} ({len(bronze)} filas)")
    print(f"  incumplidos: {n_default} ({n_default / len(bronze) * 100:.2f}%)")
    print(f"  pagados: {n_paid} | sin resolver (Late/Gracia): {n_open}")
    print(f"  DTI imputado con la mediana: "
          f"{bronze.attrs['n_dti_imputado_mediana']} préstamos")
    print(f"  antigüedad negativa llevada a 0: "
          f"{bronze.attrs['n_antiguedad_negativa_a_cero']} préstamos")
    print(f"  financiado total: ${bronze['monto_solicitado'].sum():,.2f}")
    return args.salida


if __name__ == "__main__":
    main()
