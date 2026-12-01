# Pronósticos de producción de aceite por pozo con aprendizaje supervisado

Proyecto Integrador de Dominio Autónomo (PIDA) de la Certificación como Data Scientist del Tecnológico de Monterrey, desarrollado con la metodología CRISP-DM.

Autor: Gabriel Alejandro Colina Arias.

**La pregunta:** ¿puede un modelo que aprende de miles de pozos pronosticar el aceite de los próximos 12 meses mejor que una curva de declinación de Arps ajustada pozo por pozo, y además dar escenarios P90, P50 y P10?

**La respuesta corta:** sí. En años que el modelo no vio, LightGBM tiene 16.4% menos error que Arps (WAPE de 22.7% contra 27.2%) y sus escenarios están bien calibrados (cobertura de 76.7%).

## Cómo revisarlo

### 1. Leer los notebooks

Ya traen sus salidas (tablas y gráficas), así que se leen directo en GitHub, en este orden:

| Etapa | Notebook | Qué hace |
|---|---|---|
| Datos | `02_eda/00_glosario_campos` | Unifica cómo se escribe cada campo en las 7 fuentes |
| | `02_eda/01_carga_produccion` | Carga y limpia la producción mensual por pozo |
| | `02_eda/02_campos_reservas` | Reservas 1P y producción acumulada por campo |
| | `02_eda/03_yacimiento_campo` | Formación y edad geológica por campo (va sin salidas) |
| | `02_eda/04_eda_produccion` | Análisis exploratorio, pruebas de hipótesis y mapa |
| Preparación | `03_preparacion/01_dataset_corte` | Una fila por pozo y fecha de corte, sin fuga de información |
| | `03_preparacion/02_ingenieria_caracteristicas` | Transformaciones, codificación y selección de variables |
| | `03_preparacion/03_dataset_pozo_tipo` | Dataset de pozos nuevos |
| Modelación | `04_modelado/01_linea_base_arps` | Línea base: Arps con escenarios por bootstrap |
| | `04_modelado/02_ridge` | Regresión lineal múltiple y su forma matricial con NumPy |
| | `04_modelado/03_random_forest` | Random Forest por cuantiles |
| | `04_modelado/04_lightgbm` | LightGBM con regresión por cuantiles |
| | `04_modelado/05_xgboost` | XGBoost con regresión por cuantiles |
| Evaluación | `04_modelado/06_evaluacion` | Tabla comparativa, calibración, Wilcoxon, SHAP y mapa del error |
| | `04_modelado/07_experimento_regional` | ¿Conviene un modelo por cuenca? |
| | `04_modelado/08_pozo_tipo` | Modelos y evaluación del pozo tipo |

### 2. Correr el tablero

Con Python 3.13, desde la carpeta del proyecto:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

En macOS o Linux, la segunda línea es `source .venv/bin/activate`.

Se abre en `http://localhost:8501`. Los datos que usa ya vienen en `data/app/`. Tiene seis vistas: Resumen, Pozo, Campo, Pozo tipo, Desempeño del modelo y Glosario.

## Estructura

| Carpeta | Contenido |
|---|---|
| `02_eda/` | Notebooks de entendimiento de los datos |
| `03_preparacion/` | Notebooks de preparación: dataset y variables |
| `04_modelado/` | Notebooks de modelación y evaluación |
| `app/` | Tablero en Streamlit (`app.py`) y el script que prepara sus datos (`preparar_datos.py`) |
| `src/` | Funciones que usan los notebooks y el tablero |
| `data/app/` | Datos del tablero, con nombres ficticios |
| `requirements.txt` | Librerías y versiones |

## Resultados

Conjunto de prueba (cortes de 2022 a 2024), pozos con historial:

| Modelo | WAPE | MAE (bbl) | R² | Cobertura P90-P10 |
|---|---|---|---|---|
| LightGBM (elegido) | 22.72% | 27,469 | 0.93 | 76.7% |
| XGBoost | 22.88% | 27,666 | 0.93 | 75.9% |
| Random Forest por cuantiles | 23.53% | 28,442 | 0.92 | 82.0% |
| Arps, curva determinista (referencia) | 27.18% | 32,865 | 0.90 | |
| Ridge | 27.56% | 33,315 | 0.90 | |

Lo que no se cumple es el sesgo por campo: el 55.8% de los campos queda dentro de ±10%. En el pozo tipo, el Random Forest por cuantiles tiene un WAPE de 31.5%, contra 77.0% del promedio de pozos análogos.

## Datos y nombres ficticios

Los datos son información de la CNH (Comisión Nacional de Hidrocarburos). Las fuentes crudas y los datos intermedios no se incluyen, así que los notebooks no se pueden volver a ejecutar desde el repositorio: sus resultados se leen en las salidas guardadas.

En las salidas de los notebooks y en el tablero, los pozos y los campos aparecen con nombre ficticio (`POZO-00001`, `CAMPO-0001`). Los cálculos se hacen con los datos reales; solo cambia lo que se muestra.

## Uso de asistentes de IA

Para programar me apoyé en asistentes de IA. El diseño del proyecto, las decisiones y la validación de los resultados son míos.
