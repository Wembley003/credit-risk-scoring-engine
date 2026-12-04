# Motor de scoreo crediticio + staging IFRS 9

**Autor:** Wembley Emmanuel Ibarra Tepato ([github.com/Wembley003](https://github.com/Wembley003))

**En una frase:** un motor de reglas que puntúa solicitudes de crédito
en una escala 300–850, estima su PD a 12 meses, las clasifica en
Stage 1/2/3 de IFRS 9 y calcula su pérdida esperada — con la misma
aritmética, caso por caso, que el API Java que lo espeja en producción,
y recalibrado sobre 50,000 préstamos reales de LendingClub.

## El problema que resuelve

Un comité de crédito necesita responder tres preguntas sobre cada
solicitud, en segundos y con criterios que un humano pueda explicar:
¿qué tan probable es que este acreditado deje de pagar? (PD), ¿en qué
stage IFRS 9 cae y cuánta provisión exige? (EL = PD × LGD × EAD), y
¿se aprueba, se condiciona o se rechaza? Este motor responde las tres
con una sola pasada: cuota → DTI → log-odds → PD → score → stage →
pérdida esperada → decisión.

## Honestidad primero: qué es y qué no es

**Esto es un motor de reglas de scoreo + staging IFRS 9, no un modelo
estimado.** Nadie corrió una regresión logística sobre una cartera
real para sacar estos pesos: el logit es un intercepto más ajustes
por tramos (DTI, días de mora, antigüedad crediticia, estabilidad
laboral) fijados por criterio de riesgo, y la PD sale de ese logit
por la sigmoide. Lo que cambió el 4 dic 2026 es el nivel: el
intercepto se recalibró sobre 50,000 préstamos reales de LendingClub
(−1.8 → −1.2069), así que la PD media que el motor predice (19.15%)
casi iguala el default observado (19.41%). Es una corrección de
nivel, no un modelo nuevo: los pesos por banda no se tocaron, y el
motor sigue ordenando poco (AUROC 0.5606 sobre la cartera real) —
la señal vive sobre todo en el score de buró, que este motor no
recibe como entrada. Las funciones WoE/IV, KS/Gini y PSI del repo
miden cuánto separa y cuánto se mueve el score, pero no convierten
los pesos cableados en un modelo estimado. Si buscas el modelo
estimado, no está aquí; si buscas un motor auditable cuyas salidas
se puedan reproducir al centavo en dos lenguajes y cuya calibración
de nivel está anclada en una cartera real, sí.

## Resultados

Todos los números de esta sección salen de correr el código
(`python -m scripts.run_validation`, reproducir abajo) sobre la
cartera real de LendingClub. Nada aquí es sintético: las poblaciones
de semillas 42/43 se retiraron con la migración.

### La cartera real

| Dato | Valor |
|---|---|
| Fuente | LendingClub, Hugging Face `zyplai/stabilization-uplift`, `lending_club/train.parquet` |
| Descarga | 4 dic 2026 — [enlace](https://huggingface.co/datasets/zyplai/stabilization-uplift/resolve/main/lending_club/train.parquet) |
| Tamaño / SHA-256 | 7,116,352 bytes / `5780cb18…eb69ab` (verificado por `scripts/build_bronze_lendingclub.py` antes de leerlo) |
| Préstamos | **50,000** × 112 columnas, `issue_d` 2007-07 → 2018-03 |
| Financiado total | **$721,548,750.00** |
| Default observado | **9,703 (19.41%)**: Charged Off 9,680 + Default 2 + policy Charged Off 21 |
| Pagados | 39,320 (Fully Paid 39,244 + policy Fully Paid 76) |
| Sin resolver | 977 (Late 31-120: 643, En gracia: 218, Late 16-30: 116) — excluidos de KS/AUROC/IV |
| Resueltos (validación) | **49,023**, default observado **19.79%** |

Préstamos personales sin garantía: no hay LTV ni colateral, así que
el motor no dice nada de crédito hipotecario. El score de buró es
FICO por rango (`fico_range_low` 640–845), no un score exacto. El
mapeo de cada préstamo a las entradas del motor — con sus proxies
documentados — está en `scripts/build_bronze_lendingclub.py`.

### Calibración: la PD media predicha casi iguala la observada

| Métrica | Valor |
|---|---|
| PD media predicha (50,000) | **19.15%** |
| Default observado (50,000) | **19.41%** |
| PD media predicha (resueltos) | **19.05%** vs observado **19.79%** |
| Con el intercepto viejo (−1.8) | 12.96% predicha — el motor subestimaba el nivel en 6.45 pp |

Esa brecha es lo que corrige la recalibración: un desplazamiento
de +0.5931 en el intercepto (−1.8 → −1.2069), con los pesos por
banda intactos. Cada score baja 34.25 puntos. Detalle y apéndice
WoE en [`docs/recalibration-2026-12-04.md`](docs/recalibration-2026-12-04.md).

### Discriminación y estabilidad (resueltos, n=49,023)

| Métrica | Valor | Lectura |
|---|---|---|
| KS | **0.0970** | Separación débil entre buenos y malos |
| AUROC | **0.5606** | Ordena apenas mejor que azar |
| Gini (2·AUC − 1) | **0.1211** | Consistente con el AUROC |
| PSI desarrollo (2007–2014, n=17,466) vs producción (2015–2018, n=31,557) | **0.0572 — STABLE_NO_DRIFT** | La población que llega se parece a la que calibró, aunque la cartera se volvió más riesgosa: default 16.93% → 21.38% |
| Score medio / rango | **576.0** / 361–655 | — |

El AUROC bajo no es un bug: es lo que el apéndice WoE del API Java
ya encontró — un scorecard WoE/logístico construido con estas
mismas variables llega a 0.6303 con el score de buró y a 0.5934
sin él, y este motor de reglas ni siquiera recibe el buró. El
intercepto arregla el nivel (la PD media), no el ranking. El motor
precios la EL honestamente a nivel de cartera; no es un modelo de
suscripción de producción por sí solo.

### Information Value por variable (resueltos)

| Variable | IV | Lectura |
|---|---|---|
| DTI | **0.1016** | Media: lo único que separa con algo de fuerza |
| Antigüedad crediticia | 0.0106 | Inútil por sí sola |
| Estabilidad laboral | 0.0049 | Inútil por sí sola |
| Días de mora histórica (proxy) | 0.0045 | Inútil por sí sola: las tasas de default por mora son 19.03% / 21.14% / 21.35%, casi planas |

El proxy de mora apenas separa porque el buró ya filtró en
originación y porque `delinq_2yrs` solo cubre 2 años: un moroso
de hace 3 años se ve limpio. El mismo hallazgo, con el mismo
número (IV 0.0045), está en el apéndice WoE del API Java.

### Pérdida esperada por stage IFRS 9 (resueltos, EAD $704,911,700.00)

| Stage | Créditos | EAD (MXN) | EL (MXN) | EL / EAD |
|---|---|---|---|---|
| STAGE_1_PERFORMING_12M | 11,996 | $141,952,100.00 | $2,535,038.21 | 1.79% |
| STAGE_2_LIFETIME_SICR | 26,121 | $413,706,450.00 | $68,911,210.54 | 16.66% |
| STAGE_3_DEFAULT | 10,906 | $149,253,150.00 | $67,163,917.50 | 45.00% |
| **Total** | **49,023** | **$704,911,700.00** | **$138,610,166.25** | **19.66%** |

**Leer esta tabla con cuidado.** La EL del motor por stage es la
provisión IFRS 9: Stage 3 con PD efectiva 1.0 y Stage 2 con PD
lifetime (toda la vida del crédito). En esta cartera
sobre-provisiona: el proxy de mora severa marca Stage 3 a 10,906
préstamos cuyo default real es 21.35% — el modelo trata la huella
de una mora vieja en el buró como si el préstamo estuviera hoy en
default. La EL comparable con la pérdida realizada es la EL a 12
meses (abajo), no esta provisión por stage.

### Pérdida esperada a 12 meses y LGD (la cifra comparable)

**LGD primaria de la columna: 46.26%.** Definición, con el
denominador explícito:

> LGD = Σ max(funded_amnt − total_pymnt, 0) / Σ funded_amnt
> sobre los 9,703 préstamos incumplidos.

Denominador: el `funded_amnt` de los préstamos incumplidos, no
de toda la cartera y no `out_prncp` — que vale cero en los
castigados de este archivo (usarlo da una LGD absurda de ≈ −965,
documentado por `spark-etl`). Las recuperaciones son `total_pymnt`
(todo lo cobrado: cuotas, intereses, cargos y recuperaciones
post-castigo), no solo la columna `recoveries`.

| Cifra | Valor |
|---|---|
| LGD primaria (46.26%) | Σ max(funded − total_pymnt, 0) = **$69,132,969.80** / Σ funded incumplidos $149,439,825.00 |
| Pérdida realizada (incumplidos) | **$69,132,969.80** |
| EL a 12 meses, LGD primaria, préstamo por préstamo (50,000) | **$65,665,493.13** |
| EL a 12 meses, LGD primaria (resueltos) | $63,723,542.29 |
| EL a 12 meses, LGD de contrato 0.45 (50,000) | $63,876,938.85 |
| EL del ADK por grado (citada) | $67,720,539.36 |
| EL de portfolio-analytics por segmento (citada) | $67,645,508.69 |
| LGD secundaria: 1 − recoveries / funded (solo post-castigo) | **92.10%** — EL $134,845,541.51 |

La EL a 12 meses del motor a LGD primaria ($65.67M) queda 5.0%
por debajo de la pérdida realizada ($69.13M) y 3.0% por debajo
de la EL del ADK por grado ($67.72M): la diferencia con el ADK
es la segmentación (promedios por grado contra PD préstamo por
préstamo), no la fórmula. La LGD secundaria (92.1%) mide solo lo
recuperado después del castigo e ignora los ~$70M que los
incumplidos sí pagaron en cuotas antes de castigarse: se reporta
aparte, nunca mezclada en la EL primaria.

### Decisiones (50,000)

| Decisión | Créditos | % |
|---|---|---|
| APROBADO_AUTOMATICO | 0 | 0.0% |
| APROBADO_CONDICIONADO | 29,312 | 58.6% |
| REVISION_MANUAL | 7,939 | 15.9% |
| RECHAZADO | 12,749 | 25.5% |

Nadie se auto-aprueba: el mejor score alcanzable es 655 y el tier
automático empieza en 680 (ver paridad Java).

### Tabla por banda de score (producción 2015–2018, n=31,557)

| Banda | Rango | Decisión típica | Solicitudes | Aprobación | PD calibrada | PD observada | KS acumulado | PSI banda | DTI prom. |
|---|---|---|---|---|---|---|---|---|---|
| 01_Subprime_Critico | 300–549 | RECHAZADO | 11,436 | 0.0% | 0.4375 | 0.2407 | 0.0581 | 0.0319 | 33.72% |
| 02_Subprime_Revision | 550–619 | APROBADO_CONDICIONADO | 5,669 | 51.79% | 0.1279 | 0.2445 | 0.0910 | 0.0000 | 35.55% |
| 03_Near_Prime | 620–679 | APROBADO_CONDICIONADO | 14,452 | 100.0% | 0.0515 | 0.1804 | 0.0000 | 0.0200 | 25.23% |

Las bandas 04 Prime (680–739) y 05 Super Prime (740–850) no traen
solicitudes: esta calibración no alcanza scores arriba de 655.
La PD observada supera a la calibrada en la banda 03 (18.04% vs
5.15%) y queda por debajo en la 01 (24.07% vs 43.75%): el score
abre más el abanico de lo que la realidad justifica — las bandas
sobre-ponderan la mora en esta cartera, como ya advirtió el
apéndice del API Java. Y la PD observada de la banda 02 (24.45%)
supera levemente a la de la 01 (24.07%): el score apenas ordena.

### Reconciliación con la cartera compartida (números reales)

La fórmula EL = PD × LGD × EAD del motor se verifica contra la
cartera compartida de 24 créditos que usan los proyectos hermanos
(`spark-credit-risk-etl`, dashboard, `agent-adk`, `azure-lake`):
**EAD $17,955,000.00, EL $358,595.00**.

| Segmento | Créditos | EAD (MXN) | EL (MXN) |
|---|---|---|---|
| Hipotecario | 6 | $6,150,000.00 | $44,925.00 |
| PyME | 6 | $9,900,000.00 | $192,900.00 |
| Consumo | 6 | $1,200,000.00 | $52,620.00 |
| Tarjeta | 6 | $705,000.00 | $68,150.00 |

Fuente: `spark-credit-risk-etl/data/portfolio_sample.csv`. El test
`test_el_formula_reconciles_with_shared_24_loan_portfolio` reproduce
esta suma; si la cartera no está presente en el checkout, el test se
salta en vez de inventar el número.

## Paridad con el API Java (correspondencia exacta)

Este motor es el gemelo en Python de
[`credit-risk-scoring-api-java`](https://github.com/Wembley003/credit-risk-scoring-api-java)
(`ScoringService.java` + `ScorecardProperties.java` /
`application.yml`, commit `305c0a68`). Los seis casos de referencia
del API, con los números que ese servicio verificó en vivo, se
reproducen al centavo en este repo — los tests `test_java_parity_*`
los comprueban:

| Caso | Solicitud | Score | PD 12m | Stage | EL (MXN) | Decisión |
|---|---|---|---|---|---|---|
| A — referencia | $58,000 ingr., $180,000, 24 m, sin mora | **623** | 6.26% | STAGE_2_LIFETIME_SICR | $9,818.83 | APROBADO_CONDICIONADO |
| B — 120 días mora | $30,000 ingr., $100,000, 12 m, 120 días mora | **315** | 93.36% | STAGE_3_DEFAULT | $45,000.00 | RECHAZADO |
| C — perfil fuerte | $90,000 ingr., $120,000, 12 m, sin mora | **655** | 3.71% | STAGE_1_PERFORMING_12M | $2,002.31 | APROBADO_CONDICIONADO |
| D — SICR (45 días) | $40,000 ingr., $200,000, 36 m, 45 días mora | **433** | 64.41% | STAGE_2_LIFETIME_SICR | $95,491.09 | RECHAZADO |
| E — revisión manual | $50,000 ingr., $150,000, 18 m, sin mora | **531** | 24.84% | STAGE_2_LIFETIME_SICR | $23,521.42 | REVISION_MANUAL |
| F — veto por DTI | $20,000 ingr., $150,000, 24 m, DTI 83.89% | **545** | 20.47% | STAGE_2_LIFETIME_SICR | $24,810.90 | RECHAZADO |

Además: batch `[623, 315]` en orden, y rango alcanzable **300–655**
— los pesos acotan el logit entre −3.2569 y +3.2931, así que el
peor perfil choca con el riel de 300 y el mejor llega a 655. Los
puntajes viejos de la calibración sintética (658/349/689/467/565/580)
quedan retirados.

Caso A en detalle (cuota $10,533.35, DTI 29.37%, monto máximo
sugerido $180,000.00) y caso D (LGD 0.50, PD originación 0.02)
también están en los tests. Los casos BEST (655, PD 3.71%, EL
$166.86) y WORST (300, PD 96.42%, EL $225,000.00) acotan el rango.

## Cómo funciona

```
solicitud → cuota → DTI → log-odds → PD → score 300–850
          → stage IFRS 9 → EL = PD × LGD × EAD → decisión
```

**La escala 300–850 es una regla logarítmica**, como los decibelios:
base 600 a odds 10:1, PDO 40 (cada 40 puntos duplican las odds de
ser bueno). Por eso el score se calcula en log-odds, donde la
evidencia se suma, y no en PD directamente.

**Calibración** (un solo lugar, `src/credit_scoring_engine.py`,
igual que `scorecard:` en el `application.yml` del Java):

| Parámetro | Valor |
|---|---|
| Base score / PDO / target odds | 600 / 40 / **10:1** |
| Intercepto del logit | **−1.2069** (recalibrado 4 dic 2026 sobre LendingClub; era −1.8) |
| Tasa anual (cuota) | 35% |
| DTI > 50% / 40–50% / < 25% | +1.35 / +0.70 / −0.55 |
| Mora ≥ 90 días / 30–89 / 0 días | +2.20 / +1.10 / −0.60 |
| Historial ≥ 36 m / < 12 m | −0.50 / +0.45 |
| Estabilidad ≥ 24 m / < 6 m | −0.40 / +0.50 |
| LGD / PD originación por default | 0.45 / 0.03 |
| Rechazo | score < 520, DTI > 60%, mora ≥ 90 días |
| Aprobación automática | score ≥ 680 y DTI ≤ 35% (inalcanzable: mejor score 655) |
| Aprobación condicionada | score ≥ 580 y DTI ≤ 45% |

**Staging IFRS 9:** Stage 1 provisiona 12 meses; Stage 2 se dispara
cuando la PD a 12 meses se duplica contra originación (SICR) o hay
30+ días de mora, y provisiona toda la vida del crédito con PD
lifetime = 1 − (1 − PD)^años; Stage 3 es default (90+ días de mora)
con PD efectiva 1.0. La pérdida esperada es un valor esperado en el
sentido estadístico — el promedio sobre muchos créditos idénticos,
no una predicción sobre un crédito individual.

## Estructura (Bronce → Plata → Oro)

```
src/
  credit_scoring_engine.py   Motor: scorecard, WoE/IV, KS/Gini, PSI, IFRS 9
  scoring_pipeline.py        Pipeline Bronce -> Plata -> Oro
  __init__.py
scripts/
  build_bronze_lendingclub.py   Mapea el parquet verificado de
                             LendingClub al Bronce (verifica SHA-256)
  run_validation.py          Valida sobre la cartera real y
                             regenera resultados + tabla estrella BI
data/
  lendingclub_applicants.csv    Bronce real: 50,000 préstamos
                             LendingClub mapeados (ver arriba)
docs/
  recalibration-2026-12-04.md  La recalibración: qué cambió, por
                             qué, y el apéndice WoE
outputs/
  validation_results.json    Todas las métricas de la corrida
tests/
  test_scoring_engine.py     Paridad Java + métricas (15 tests)
  test_pipeline.py           Pipeline + reconciliación EL (7 tests)
bi_powerbi_tableau/
  datasets_estrella/         Tabla estrella por banda (regenerada)
  powerbi/                   Medidas DAX + tema
  tableau/                   Libro .twb con los campos reales
```

- **Bronce:** `data/lendingclub_applicants.csv` — los 50,000
  préstamos tal como se mapearon del parquet, con el desenlace
  observado (1/0/vacío) y las columnas de auditoría (`total_pymnt`,
  `recoveries`) para recomputar la LGD sin volver al parquet. El
  parquet original no vive en el repo; se reconstruye con
  `scripts/build_bronze_lendingclub.py`.
- **Plata:** solicitudes validadas y puntuadas (score, PD, stage, EL,
  decisión, DTI, cuota). Una fila por solicitud.
- **Oro:** agregados para gobierno del modelo y BI — KS/AUROC/Gini,
  IV por variable, PSI y la tabla estrella por banda de score.

## Reproducir

```bash
pip install -r requirements.txt

# Una solicitud (el caso de referencia: score 623, PD 6.26%)
python -m src.credit_scoring_engine

# Reconstruir el Bronce desde el parquet verificado de LendingClub
# (lo descarga de Hugging Face; verifica el SHA-256 antes de leerlo)
python -m scripts.build_bronze_lendingclub

# Validación completa + regenerar resultados y tabla BI
python -m scripts.run_validation

# Pruebas: 22 (21 en verde, 1 omitido si la cartera compartida de
# 24 créditos no está presente en el checkout)
pytest -v
```

La validación es determinista: dos corridas sobre el mismo Bronce
dan los mismos archivos byte a byte (salvo los timestamps por
solicitud en la Plata, que no se versionan).

## Correcciones de esta versión (4 dic 2026)

1. **Migración a cartera real + recalibración del intercepto.**
   El repo corría sobre poblaciones sintéticas (semillas 42/43,
   default generado por un logit separado). Ahora corre sobre
   50,000 préstamos reales de LendingClub y el intercepto se
   recalibró de −1.8 a −1.2069 (corrección de nivel, pesos
   intactos), alineado con el API Java (commit `305c0a68`) y con
   la recalibración publicada del ADK. Los casos de referencia
   pasan a 623/315/655/433/531/545 y el rango alcanzable a
   300–655. Detalle en `docs/recalibration-2026-12-04.md`.
2. **WoE con variables de pocos valores.** `compute_woe_iv` usaba
   quintiles (`qcut`) y en el proxy de mora (solo 0/45/120, 67%
   en 0) los quintiles colapsaban en un solo tramo y el IV salía
   0.0 por construcción. Ahora, si los quintiles colapsan a menos
   de 2 tramos, se agrupa por valor. El IV de mora queda en
   0.0045 — el mismo que el análisis WoE independiente del API
   Java — y el hallazgo es que no hay señal, no que no se midió.
3. **Ingreso cero aceptado en el Bronce.** LendingClub registra
   `annual_inc = 0` en 13 préstamos (ingreso no declarado);
   `validate_bronze` los rechazaba. Ahora los acepta y el motor
   los tasa con DTI 1.0, como ya hacía `evaluate_applicant`.
4. **Odds 50:1 → 10:1.** El README original decía "Odds = 50:1"
   pero el código traía `target_odds = 10.0` por defecto. El código
   manda — y el API Java lo confirma (10:1 en `application.yml`) —:
   el README mentía y se corrigió.
5. **Redondeo a la Java.** Python `round()` es bancario (mitad al
   par); Java `Math.round` es mitad hacia arriba. El motor ahora
   redondea mitad hacia arriba para dar el mismo centavo que el API
   en la misma solicitud (los 6 casos de paridad lo comprueban).
6. **`np.trapz` eliminado en NumPy 2.x.** El `compute_ks_and_gini`
   original usaba `np.trapz` y fallaba en NumPy ≥ 2.0; ahora usa
   `np.trapezoid` con fallback.
7. **El `.twb` era un esqueleto vacío** (808 bytes, 3 hojas con
   `<table />` vacío). Reescrito con el datasource real al CSV
   estrella y tres hojas con los campos reales. Verificado como XML
   bien formado; no se abrió en Tableau Desktop en esta máquina
   (ver `bi_powerbi_tableau/README.md`).
8. **La tabla estrella traía números sin origen** (mismo IV 0.482 en
   las 5 bandas). Regenerada desde corridas reales del motor; las
   bandas 04 y 05 quedan vacías porque la calibración no llega a
   680+.
9. **Reenmarcado honesto:** el repo se presentaba como modelo
   estimado; es un motor de reglas. El README ahora lo dice así.

## Módulo BI (`bi_powerbi_tableau/`)

Tabla estrella por banda de score con PD calibrada y observada, KS
acumulado y PSI por banda; medidas DAX (PD ponderada, brecha de
calibración, KS máximo, PSI total con semáforo) y libro Tableau con
tres hojas (calibración, KS, PSI). Detalle y límites en
[`bi_powerbi_tableau/README.md`](bi_powerbi_tableau/README.md).

## Contacto / consultoría

Wembley Emmanuel Ibarra Tepato — Balance Risk Specialist, Bancomext ·
Credit risk & data: SQL, Python, Spark, Power BI · Credit-risk
consulting for lenders — wembleibarra@gmail.com ·
[github.com/Wembley003](https://github.com/Wembley003)

---

*MIT License — ver `LICENSE`.*
