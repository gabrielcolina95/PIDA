# Pronósticos de producción de aceite por pozo con aprendizaje supervisado

Proyecto Integrador de Dominio Autónomo (PIDA) de la Certificación como Data Scientist del Tecnológico de Monterrey. Compara modelos de aprendizaje supervisado contra el modelo de declinación de Arps para pronosticar la producción de aceite de los próximos 12 meses por pozo, con escenarios P90, P50 y P10. Se desarrolla con la metodología CRISP-DM.

Autor: Gabriel Alejandro Colina Arias.

## Datos

Información de la CNH (Comisión Nacional de Hidrocarburos). Las fuentes crudas y los datos intermedios no se incluyen en el repositorio.

## Estructura

| Carpeta | Contenido |
|---|---|
| `01_negocio/` | Propuesta y diccionario de variables |
| `02_eda/` | Notebooks de exploración de los datos |
| `03_preparacion/` | Construcción del dataset pozo-fecha de corte |
| `04_modelado/` | Línea base de Arps, modelos, cuantiles y evaluación |
| `app/` | Tablero en Streamlit |
| `src/` | Módulos reutilizables (`campos.py`: glosario y normalización de nombres de campo) |
| `data/` | Datos intermedios (no se suben) |

Los notebooks de `02_eda/` se corren en orden (00 a 04): cada uno usa los archivos que genera el anterior.

## Uso de asistentes de IA

Para programar me apoyé en asistentes de IA. El diseño del proyecto, las decisiones y la validación de los resultados son míos.

## Entorno

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
