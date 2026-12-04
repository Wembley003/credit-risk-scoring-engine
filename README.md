# Motor de scoreo crediticio + staging IFRS 9

**Autor:** Wembley Emmanuel Ibarra Tepato ([github.com/Wembley003](https://github.com/Wembley003))

**En una frase:** un motor de reglas que puntúa solicitudes de crédito
en una escala 300–850, estima su PD a 12 meses, las clasifica en
Stage 1/2/3 de IFRS 9 y calcula su pérdida esperada — con la misma
aritmética, caso por caso, que el API Java que lo espeja en producción.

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
real para sacar estos pesos: el logit es un intercepto (−1.8) más
ajustes por tramos (DTI, días de mora, antigüedad crediticia,
estabilidad laboral) fijados por criterio de riesgo, y la PD sale de
ese logit por la sigmoide. Las funciones WoE/IV, KS/Gini y PSI del
repo miden cuánto separa y cuánto se mueve el score, pero no
convierten los pesos cableados en un modelo estimado. Si buscas el
modelo estimado, no está aquí; si buscas un motor auditable cuyas
salidas se puedan reproducir al centavo en dos lenguajes, sí.

## Resultados

Todos los números de esta sección salen de correr el código
(`python -m scripts.run_validation`, reproducir abajo). Población
**sintética**: desarrollo n=2000 (semilla 42), producción n=1000
(semilla 43, con leve desplazamiento en ingreso y mora). El default
observado se genera con un logit **separado** del scorecard — mismos
conductores, pesos distintos y ruido — así el KS y el AUROC miden
discriminación real y no memoria del propio modelo. Los únicos
números no sintéticos del repo son los casos de referencia Java y la
reconciliación EL de la cartera compartida (abajo).

### Discriminación y estabilidad (desarrollo, n=2000)

| Métrica | Valor | Lectura |
|---|---|---|
| KS | **0.2957** | Separación moderada entre buenos y malos |
| AUROC | **0.6695** | Ordena mejor que azar, lejos de perfecto |
| Gini (2·AUC − 1) | **0.3391** | Consistente con el AUROC |
| PSI desarrollo vs producción | **0.0100 — STABLE_NO_DRIFT** | La población que llega se parece a la que calibró |
| Tasa de default observada | **16.65%** (desarrollo) / 16.50% (producción) | — |
| PD media calibrada | **12.83%** | El motor subestima la PD en **+3.82 pp** en esta población sintética: conservador en score, optimista en nivel de PD. Es un hallazgo de la validación, no un error de código: el proceso generador no es el scorecard. |
| Score medio / rango | **604.3** / 366–689 | — |

### Information Value por variable (desarrollo)

| Variable | IV | Lectura |
|---|---|---|
| Días de mora histórica | **0.3490** | Fuerte: lo que más separa buenos de malos |
| Antigüedad crediticia | 0.0521 | Débil |
| DTI | 0.0492 | Débil |
| Estabilidad laboral | 0.0106 | Inútil por sí sola |

### Pérdida esperada por stage IFRS 9 (desarrollo, EAD $321,247,617.87)

| Stage | Créditos | EAD (MXN) | EL (MXN) | EL / EAD |
|---|---|---|---|---|
| STAGE_1_PERFORMING_12M | 855 | $123,673,889.36 | $2,236,587.71 | 1.81% |
| STAGE_2_LIFETIME_SICR | 993 | $173,802,921.55 | $18,090,405.67 | 10.41% |
| STAGE_3_DEFAULT | 152 | $23,770,806.96 | $11,066,722.21 | 46.56% |
| **Total** | **2000** | **$321,247,617.87** | **$31,393,715.59** | **9.77%** |

Stage 2 concentra la mayor parte de la provisión: es el stage donde
el modelo admite que el mundo cambió (la PD se duplicó contra
originación o hay 30+ días de mora) y el horizonte pasa de 12 meses
a toda la vida del crédito.

### Decisiones (desarrollo, n=2000)

| Decisión | Créditos | % |
|---|---|---|
| APROBADO_AUTOMATICO | 190 | 9.5% |
| APROBADO_CONDICIONADO | 1064 | 53.2% |
| REVISION_MANUAL | 423 | 21.2% |
| RECHAZADO | 323 | 16.2% |

### Tabla por banda de score (producción, n=1000)

| Banda | Rango | Decisión típica | Solicitudes | Aprobación | PD calibrada | PD observada | KS acumulado | PSI banda | DTI prom. |
|---|---|---|---|---|---|---|---|---|---|
| 01_Subprime_Critico | 300–549 | RECHAZADO | 192 | 0.0% | 0.4130 | 0.3750 | 0.2927 | 0.0008 | 41.48% |
| 02_Subprime_Revision | 550–619 | REVISION_MANUAL | 365 | 41.1% | 0.1135 | 0.1507 | 0.2547 | 0.0012 | 40.66% |
| 03_Near_Prime | 620–679 | APROBADO_CONDICIONADO | 362 | 100.0% | 0.0412 | 0.0884 | 0.0535 | 0.0009 | 30.38% |
| 04_Prime | 680–739 | APROBADO_AUTOMATICO | 81 | 100.0% | 0.0208 | 0.0741 | 0.0000 | 0.0022 | 19.61% |

La banda 05 Super Prime (740–850) no trae solicitudes: esta
calibración no alcanza scores arriba de 689 (ver rango alcanzable
abajo). La PD observada supera a la calibrada en todas las bandas:
misma brecha de calibración de +3.82 pp, vista por banda.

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
`application.yml`). Los seis casos de referencia del API, con los
números que ese servicio verificó en vivo, se reproducen al centavo
en este repo — los tests `test_java_parity_*` los comprueban:

| Caso | Solicitud | Score | PD 12m | Stage | EL (MXN) | Decisión |
|---|---|---|---|---|---|---|
| A — referencia | $58,000 ingr., $180,000, 24 m, sin mora | **658** | 3.56% | STAGE_1_PERFORMING_12M | $2,881.27 | APROBADO_CONDICIONADO |
| B — 120 días mora | $30,000 ingr., $100,000, 12 m, 120 días mora | **349** | 88.59% | STAGE_3_DEFAULT | $45,000.00 | RECHAZADO |
| C — perfil fuerte | $90,000 ingr., $120,000, 12 m, sin mora | **689** | 2.08% | STAGE_1_PERFORMING_12M | $1,125.16 | APROBADO_AUTOMATICO |
| D — SICR (45 días) | $40,000 ingr., $200,000, 36 m, 45 días mora | **467** | 50.00% | STAGE_2_LIFETIME_SICR | $87,500.00 | RECHAZADO |
| E — revisión manual | $50,000 ingr., $150,000, 18 m, sin mora | **565** | 15.45% | STAGE_2_LIFETIME_SICR | $15,019.14 | REVISION_MANUAL |
| F — veto por DTI | $20,000 ingr., $150,000, 24 m, DTI 83.89% | **580** | — | — | — | RECHAZADO |

Además: batch `[658, 349]` en orden, y rango alcanzable **311–689**
— los pesos acotan el logit entre −3.85 y +2.70, así que los rieles
300 y 850 son guardarraíles para futuras recalibraciones, no scores
que esta calibración alcance.

Caso A en detalle (cuota $10,533.35, DTI 29.37%, monto máximo
sugerido $180,000.00) y caso D (PD exactamente 50.00%: logit 0.0)
también están en los tests.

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
| Intercepto del logit | −1.8 |
| Tasa anual (cuota) | 35% |
| DTI > 50% / 40–50% / < 25% | +1.35 / +0.70 / −0.55 |
| Mora ≥ 90 días / 30–89 / 0 días | +2.20 / +1.10 / −0.60 |
| Historial ≥ 36 m / < 12 m | −0.50 / +0.45 |
| Estabilidad ≥ 24 m / < 6 m | −0.40 / +0.50 |
| LGD / PD originación por default | 0.45 / 0.03 |
| Rechazo | score < 520, DTI > 60%, mora ≥ 90 días |
| Aprobación automática | score ≥ 680 y DTI ≤ 35% |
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
  run_validation.py          Genera poblaciones sintéticas, valida y
                             regenera resultados + tabla estrella BI
data/
  applicants_synthetic_seed42.csv    Desarrollo, n=2000 (sintético)
  applicants_production_seed43.csv   Producción, n=1000 (sintético)
outputs/
  validation_results.json    Todas las métricas de la corrida
tests/
  test_scoring_engine.py     Paridad Java + métricas (15 tests)
  test_pipeline.py           Pipeline + reconciliación EL (6 tests)
bi_powerbi_tableau/
  datasets_estrella/         Tabla estrella por banda (regenerada)
  powerbi/                   Medidas DAX + tema
  tableau/                   Libro .twb con los campos reales
```

- **Bronce:** solicitudes tal como llegaron (CSV crudo). No se limpia
  nada: es el registro de lo que se recibió.
- **Plata:** solicitudes validadas y puntuadas (score, PD, stage, EL,
  decisión, DTI, cuota). Una fila por solicitud.
- **Oro:** agregados para gobierno del modelo y BI — KS/AUROC/Gini,
  IV por variable, PSI y la tabla estrella por banda de score.

## Reproducir

```bash
pip install -r requirements.txt

# Una solicitud (el caso de referencia: score 658, PD 3.56%)
python -m src.credit_scoring_engine

# Validación completa + regenerar resultados y tabla BI
python -m scripts.run_validation

# Pruebas: 21 en verde
pytest -v
```

La validación es determinista: dos corridas con las mismas semillas
dan los mismos archivos byte a byte.

## Correcciones de esta versión (4 dic 2026)

1. **Odds 50:1 → 10:1.** El README original decía "Odds = 50:1"
   pero el código traía `target_odds = 10.0` por defecto. El código
   manda — y el API Java lo confirma (10:1 en `application.yml`) —:
   el README mentía y se corrigió.
2. **Redondeo a la Java.** Python `round()` es bancario (mitad al
   par); Java `Math.round` es mitad hacia arriba. El motor ahora
   redondea mitad hacia arriba para dar el mismo centavo que el API
   en la misma solicitud (los 6 casos de paridad lo comprueban).
3. **`np.trapz` eliminado en NumPy 2.x.** El `compute_ks_and_gini`
   original usaba `np.trapz` y fallaba en NumPy ≥ 2.0; ahora usa
   `np.trapezoid` con fallback.
4. **El `.twb` era un esqueleto vacío** (808 bytes, 3 hojas con
   `<table />` vacío). Reescrito con el datasource real al CSV
   estrella y tres hojas con los campos reales. Verificado como XML
   bien formado; no se abrió en Tableau Desktop en esta máquina
   (ver `bi_powerbi_tableau/README.md`).
5. **La tabla estrella traía números sin origen** (mismo IV 0.482 en
   las 5 bandas). Regenerada desde corridas reales del motor; la
   banda 05 queda vacía porque la calibración no llega a 740+.
6. **Reenmarcado honesto:** el repo se presentaba como modelo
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
