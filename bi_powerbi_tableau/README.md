# Módulo BI — Power BI y Tableau (`bi_powerbi_tableau/`)

Capa de gobierno del modelo para Power BI y Tableau Desktop, alimentada
por la tabla estrella que genera el pipeline Oro
(`scripts/run_validation.py`).

## Qué hay aquí, sin prometer de más

* **`datasets_estrella/Fact_Scorecard_WoE_PSI_KS.csv`**: tabla estrella
  por banda de score, regenerada con números reales de la cartera
  de LendingClub (desarrollo = originación 2007–2014, n=17,466;
  producción = 2015–2018, n=31,557). Una fila por banda con
  solicitudes evaluadas, tasa de aprobación, PD calibrada del
  motor, PD observada, KS acumulado, PSI de la banda y DTI
  promedio. Las bandas 04 Prime (680-739) y 05 Super Prime
  (740-850) no traen filas: esta calibración no alcanza scores
  arriba de 655 (ver README principal, sección de paridad Java).
* **`powerbi/Medidas_DAX_Scorecard_WoE_KS.dax`**: medidas DAX sobre
  esa tabla — PD ponderada, PD observada ponderada, brecha de
  calibración en puntos porcentuales, KS máximo, PSI total con
  semáforo (ESTABLE / VIGILAR / RECALIBRAR) y tasa de aprobación
  ponderada.
* **`powerbi/Tema_Ejecutivo_Scorecard.json`**: tema corporativo de
  Power BI (paleta verde/azul).
* **`tableau/Tablero_Calibracion_Scorecard_FICO.twb`**: libro de
  Tableau con datasource al CSV estrella y tres hojas con los campos
  reales: (1) curva de calibración score-PD, (2) poder
  discriminatorio KS, (3) estabilidad PSI por banda. El `.twb` se
  escribió con los campos reales del CSV y se verificó como XML bien
  formado; **no se abrió en Tableau Desktop en esta máquina** — al
  abrirlo, reconecta el datasource al CSV si la ruta relativa no
  resuelve.

## Cómo regenerar la tabla estrella

```bash
python -m scripts.run_validation
```

Reescribe el CSV y `outputs/validation_results.json` con los números
de la corrida. Los números del README principal salen de esa corrida.
