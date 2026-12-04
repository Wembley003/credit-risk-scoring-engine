# Recalibration on real LendingClub data — 4 December 2026

The scorecard was recalibrated on real loans. The previous calibration
was synthetic (invented weights on invented borrowers, validated
against a separately generated default); this one is anchored to
50,000 resolved LendingClub loans. The recalibration adopted here is
the one the author's ADK agent already published
(`credit-risk-agent-adk`, commit `69aecf45`) and the Java API
reproduced (`credit-risk-scoring-api-java`, commit `305c0a68`), so
the whole credit column shares one scorecard. The full WoE appendix
lives in the Java repo's `docs/recalibration-2026-12-04.md`; this
note records what changed on the Python side and what the real
portfolio says about this engine.

## Source

- **Portfolio:** LendingClub, personal unsecured loans, `issue_d`
  2007-07 to 2018-03. File `lendingclub-zyplai-train.parquet`,
  50,000 loans × 112 columns, 7,116,352 bytes.
- **Origin:** Hugging Face dataset `zyplai/stabilization-uplift`,
  `lending_club/train.parquet` — a documented subset of the
  original LendingClub data.
  <https://huggingface.co/datasets/zyplai/stabilization-uplift/resolve/main/lending_club/train.parquet>
- **Downloaded:** 4 December 2026. **SHA-256:**
  `5780cb1819e822325946db81ad2280e6bbab92c1c0412e9ac4d5f234d4eb69ab`
  (verified by `scripts/build_bronze_lendingclub.py` before reading).
- **Bronze in this repo:** `data/lendingclub_applicants.csv` — the
  50,000 loans mapped to the engine's inputs (mapping and proxies
  documented in `scripts/build_bronze_lendingclub.py`). The parquet
  itself is not versioned here.
- **Total funded:** $721,548,750. Total recoveries (post-charge-off
  column): $11,804,810.22.
- **Default definition:** 9,703 loans (19.41%) — Charged Off 9,680
  + Default 2 + the 21 "Does not meet the credit policy.
  Status:Charged Off". Same definition as
  `credit-risk-portfolio-analytics` and the Java API.

## The adopted recalibration: intercept only

The old scorecard, applied to the 50,000 real loans, predicted a
mean PD of **12.96%** when the observed default rate is **19.41%**.
The correction is of level, not of shape:

- **Intercept: −1.8 → −1.2069** (shift +0.5931).
- **Band weights: untouched.** DTI (above 50% +1.35, 40–50% +0.70,
  below 25% −0.55), delinquency (90+ days +2.20, 30+ days +1.10,
  clean −0.60), history (36+ months −0.50, under 12 months +0.45),
  stability (24+ months −0.40, under 6 months +0.50).
- **Decision thresholds: untouched** (reject 520, conditional 580,
  auto 680), because a score of 680 still means the same thing
  (PD 2.44%).
- **LGD default: untouched at 45%** — the contract default shared
  with the Java API and the ADK agent. Origination-PD default:
  untouched at 3%.
- **Every score drops 34.25 points.** Reference cases: 658 → 623,
  349 → 315, 689 → 655, 467 → 433, 565 → 531, 580 → 545.

Verification in this repo (`python -m scripts.run_validation`):
mean predicted PD **19.15%** on all 50,000 loans (19.05% on the
49,023 resolved) against 19.41% observed (19.79% on resolved). The
0.01 pp gap against the Java replica's 19.14% comes from rounding
the mapped inputs to cents in the Bronze CSV.

Two honest consequences, stated in the ADK publication and adopted
here:

1. The reference application (case A) now lands in **Stage 2**: its
   6.26% PD is 2.09x the 3% origination PD.
2. The best achievable score is **655** and the auto-approval
   threshold stays at 680, so **no profile is automatically
   approved** for now. Lowering the threshold to recover the
   automatic tier would approve riskier loans with the same stamp.
   The worst profile hits the 300 rail. Achievable range:
   **300–655** (was 311–689).

## Reference cases (contract with the Java API)

Same inputs as before; new outputs. These values are identical to
the ADK agent's published table (commit `69aecf45`) and to the Java
API's tests (commit `305c0a68`). EL uses the LGD default (45%)
unless the case states `lgd_severidad` explicitly. Stage names are
the Java API's full strings.

| Case | Score | PD 12m % | Stage | EL (MXN) | Decision |
|---|---|---|---|---|---|
| A | **623** | 6.26 | STAGE_2_LIFETIME_SICR | 9818.83 | APROBADO_CONDICIONADO |
| B | **315** | 93.36 | STAGE_3_DEFAULT | 45000.00 | RECHAZADO |
| C | **655** | 3.71 | STAGE_1_PERFORMING_12M | 2002.31 | APROBADO_CONDICIONADO |
| D | **433** | 64.41 | STAGE_2_LIFETIME_SICR | 95491.09 | RECHAZADO |
| E | **531** | 24.84 | STAGE_2_LIFETIME_SICR | 23521.42 | REVISION_MANUAL |
| F | **545** | 20.47 | STAGE_2_LIFETIME_SICR | 24810.90 | RECHAZADO |
| BEST | **655** | 3.71 | STAGE_1_PERFORMING_12M | 166.86 | APROBADO_CONDICIONADO |
| WORST | **300** | 96.42 | STAGE_3_DEFAULT | 225000.00 | RECHAZADO |

Old reference scores for the record (synthetic calibration, retired):
658 / 349 / 689 / 467 / 565 / 580.

## Loss given default — definition (read this before quoting the number)

**Primary LGD = 46.26%.** This is the column's shared definition:

> LGD = 1 − recoveries / outstanding-principal-at-default, where
> recoveries = `total_pymnt` (everything collected: instalments,
> interest, fees and post-charge-off recoveries) and
> outstanding-principal-at-default = `funded_amnt` aggregated over
> the defaulted loans. Per loan the loss is
> `max(funded_amnt − total_pymnt, 0)`.

In one line: **Σ max(funded_amnt − total_pymnt, 0) / Σ funded_amnt**
over the defaulted loans = **0.4626**. Recomputed in this repo from
the Bronze (`scripts/run_validation.py`): realised loss
$69,132,969.80 over $149,439,825.00 of funded defaulted loans.

**Denominator, explicitly: the `funded_amnt` of the defaulted loans,
not of the whole portfolio and not `out_prncp`.** The column named
`out_prncp` cannot be the denominator in this file: it is the live
remaining balance and is 0 for all 9,680 Charged Off loans. Using
it literally gives division by zero (and a naive
1 − recoveries/out_prncp gives an absurd LGD of about −965).

**Portfolio EL at the primary LGD, 12-month, loan by loan:
$65,665,493.13** (50,000 loans; $63,723,542.29 on the 49,023
resolved). The ADK's grade-by-grade figure is $67,720,539.36 and
portfolio-analytics' by-segment figure is $67,645,508.69. The ~3%
gap is the segmentation (grade means vs loan-level PDs), not the
formula. Realised loss on the defaulted loans: $69,132,969.80 —
the 12-month EL at primary LGD sits 5.0% below what was actually
lost.

**Secondary LGD = 92.1%: LGD = 1 − recoveries / `funded_amnt`, with
recoveries = only the `recoveries` column (post-charge-off).** It
measures what is recovered *after* charge-off and ignores the ~$70M
defaulted borrowers did pay in instalments before charging off.
Portfolio EL at this LGD: $134,845,541.51. Reported separately,
never mixed into the primary EL.

## What the real portfolio says about this engine

Validation on the 49,023 resolved loans
(`outputs/validation_results.json`):

- **Ranking is weak: KS 0.0970, AUROC 0.5606, Gini 0.1211.** The
  intercept correction fixes the level (mean PD), not the ranking.
  An independent WoE-logistic scorecard built from these variables
  scores AUC 0.6303 with the bureau score and 0.5934 without it
  (Java repo appendix); this rules engine does not take the bureau
  score as an input at all.
- **IV by variable:** DTI 0.1016 (the only medium signal),
  history 0.0106, stability 0.0049, delinquency proxy 0.0045. Bad
  rates by mora proxy are 19.03% / 21.14% / 21.35% — nearly flat.
  The bands over-weight delinquency in this portfolio.
- **Stage EL over-provisions.** The engine's IFRS 9 provision on
  resolved loans is $138,610,166.25: Stage 3 alone contributes
  $67,163,917.50 at effective PD 1.0 on 10,906 loans that carry
  the severe-mora proxy but default only 21.35% of the time. The
  proxy maps a historical bureau trace to "in default today", and
  the staging believes it. The comparable 12-month EL is $65.67M
  at primary LGD, not $138.61M.
- **Drift is stable but the vintages got riskier:** PSI 0.0572
  (development 2007–2014 vs production 2015–2018), with the
  observed default rate rising from 16.93% to 21.38%.

## What changed in the Python engine

- Intercept −1.8 → −1.2069. Nothing else in the calibration block
  changed.
- Reference cases re-pinned to 623 / 315 / 655 / 433 / 531 / 545;
  bounds test now pins 655 / 300 (worst hits the rail); the
  auto-approval test now asserts no profile reaches 680.
- Synthetic populations (seeds 42/43) deleted; validation now runs
  on `data/lendingclub_applicants.csv` (50,000 real loans).
- `compute_woe_iv`: falls back to value-based bins when the
  quintiles collapse to a single bucket (mora proxy), so the IV
  measures the variable instead of the binning.
- `validate_bronze`: accepts zero income (13 LendingClub loans
  report `annual_inc = 0`); the engine already priced them at
  DTI 1.0.
- `gold_validation` / `gold_score_band_table`: unresolved loans
  (Late / In grace period, no observed outcome) are excluded from
  KS/AUROC/IV, not counted as good or bad.

## Limitations, stated plainly

- Unsecured personal loans, no collateral: there is no LTV or
  mortgage UPB in this portfolio, so the scorecard says nothing
  about secured lending.
- The bureau bands in the Java appendix are calibrated only on
  FICO 640–845 (this file's observed range; LendingClub accepted
  no one below 640 in this era).
- The delinquency proxy is coarse, and the mora bands over-weight
  delinquency (see above). If a future portfolio carries true
  days-past-due history, re-estimate the mora weights.
- The model is weak as a ranker (AUROC 0.56) and the intercept
  correction does not change that: it fixes the level (mean PD),
  not the ranking. It prices EL honestly at the portfolio level
  at 12 months, but it is not a production underwriting model on
  its own.
- The instalment is priced at the engine's fixed 35% annual rate,
  not at each loan's contractual `int_rate`: the DTI the engine
  computes on LendingClub loans is therefore higher than the
  borrower's contractual DTI. The 35% is the engine's pricing
  assumption, shared with the Java API for parity.
