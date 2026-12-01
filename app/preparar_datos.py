"""Prepara los archivos que usa el tablero, ya seudonimizados, en data/app/. Se corre una vez y cada vez que cambien los pronósticos."""
#se corre con: .venv\Scripts\python app\preparar_datos.py
#todo pasa por src/seudonimizar.py: en data/app/ no queda ningún nombre real de pozo ni de campo, ni identificadores,
#ni coordenadas geográficas, ni datos crudos de yacimientos. La posición de los pozos se guarda en km respecto a
#un origen arbitrario, solo para dibujar el mapa de puntos
from pathlib import Path
import json
import sys

import geopandas
import joblib
import numpy as np
import pandas as pd
import shap
from quantile_forest import RandomForestQuantileRegressor
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ))
from src import caracteristicas as car
from src import metricas
from src import modelos as mo
from src import pozo_tipo as pt
from src import seudonimizar as se

INTERIM, PROCESSED, APP = RAIZ / "data" / "interim", RAIZ / "data" / "processed", RAIZ / "data" / "app"
APP.mkdir(parents=True, exist_ok=True)
LLAVE = ["Identificador", "fecha_corte"]

#nombres legibles de las variables, para la vista de pozo
ETIQUETAS = {
    "log_qo_ultimo": "Gasto del último mes", "log_qo_prom_3m": "Gasto promedio de 3 meses", "log_qo_prom_12m": "Gasto promedio de 12 meses",
    "log_qo_inicial": "Gasto inicial", "razon_ult_3m": "Último mes contra el trimestre", "razon_3m_12m": "Trimestre contra el año",
    "razon_12m_inicial": "Año contra el gasto inicial", "tendencia_12m": "Tendencia de 12 meses", "meses_cerrado_12m": "Meses cerrado (últimos 12)",
    "log_edad_pozo": "Edad del pozo", "log_np_acumulada": "Producción acumulada", "log_rga": "Relación gas-aceite", "corte_agua": "Corte de agua",
    "log_reservas_1p_recuperables": "Reserva recuperable del campo", "log_reservas_1p_remanentes": "Reserva remanente del campo",
    "fraccion_recuperada": "Fracción recuperada del campo", "edad_ma": "Edad geológica", "latitud": "Ubicación (norte-sur)", "longitud": "Ubicación (este-oeste)",
    "campo_te": "Historial del campo", "campo_n_previo": "Pozos previos del campo", "formacion_te": "Historial de la formación",
    "log_qo_lag_2": "Gasto de hace 2 meses", "log_qo_lag_3": "Gasto de hace 3 meses", "log_qo_lag_6": "Gasto de hace 6 meses", "log_qo_lag_12": "Gasto de hace 12 meses",
    "porosidad_pct": "Porosidad", "log_permeabilidad_md": "Permeabilidad", "api": "Densidad del aceite (°API)", "profundidad_media_m": "Profundidad del yacimiento",
    "presion_inicial_kgcm2": "Presión inicial", "temperatura_c": "Temperatura del yacimiento",
}


def etiqueta(variable):
    if variable in ETIQUETAS:
        return ETIQUETAS[variable]
    for prefijo, nombre in [("cuenca_", "Cuenca"), ("ubicacion_", "Ubicación"), ("provincia_geologica_", "Provincia geológica"), ("periodo_", "Periodo geológico"), ("litologia_grupo_", "Litología")]:
        if variable.startswith(prefijo):
            return nombre
    return {"sin_reserva": "Campo sin reserva", "sin_yacimiento": "Sin datos de yacimiento", "sin_tendencia": "Sin historial para la tendencia", "coord_aproximada": "Ubicación aproximada"}.get(variable, variable)


def posiciones_km(tabla):
    """Regresa la posición relativa de cada pozo (km respecto a un origen arbitrario); la latitud y la longitud no se guardan."""
    con = tabla.dropna(subset=["latitud", "longitud"])
    g = geopandas.GeoSeries(geopandas.points_from_xy(con["longitud"], con["latitud"]), crs="EPSG:4326").to_crs(epsg=6372)
    x = pd.Series(g.x.to_numpy(), index=con.index)
    y = pd.Series(g.y.to_numpy(), index=con.index)
    return ((x - ORIGEN[0]) / 1000).round(1).reindex(tabla.index), ((y - ORIGEN[1]) / 1000).round(1).reindex(tabla.index)


# ---- NOMBRES FICTICIOS ----
pozos_inv = pd.read_parquet(INTERIM / "pozos.parquet")
se.actualizar_pozos(pozos_inv["Identificador"])
glosario = pd.read_csv(RAIZ / "data" / "ref" / "glosario_campos.csv", dtype=str, keep_default_na=False)
se.actualizar_campos(glosario["campo_id"])
NOMBRES_REALES = list(pozos_inv["nombre"]) + list(pozos_inv["nombre_norm"]) + list(glosario["nombre_canonico"]) + list(glosario["reservas_sih"]) + list(glosario["inventario"])

todos = pozos_inv.dropna(subset=["latitud", "longitud"])
g_todos = geopandas.GeoSeries(geopandas.points_from_xy(todos["longitud"], todos["latitud"]), crs="EPSG:4326").to_crs(epsg=6372)
ORIGEN = (float(g_todos.x.mean()) + 137_000.0, float(g_todos.y.mean()) - 59_000.0)   # origen arbitrario, desplazado

# ---- ESCENARIO 1 ----
df = pd.read_parquet(PROCESSED / "dataset_modelo.parquet")
lgbm = pd.read_parquet(PROCESSED / "pred_lightgbm.parquet")
arps = pd.read_parquet(PROCESSED / "pred_arps.parquet")
assert (lgbm[LLAVE].to_numpy() == df[LLAVE].to_numpy()).all()

pron = df[LLAVE + ["conjunto", "campo_id", "cuenca", "ubicacion", "latitud", "longitud", "np_12m_futura", "qo_ultimo", "qo_prom_12m", "meses_cerrado_12m", "edad_pozo", "tendencia_12m"]].copy()
pron[["p90", "p50", "p10"]] = lgbm[["p90", "p50", "p10"]].to_numpy()
pron = pron.merge(arps[LLAVE + ["arps_determinista", "arps_p90", "arps_p10", "ingenuo", "qi", "di", "b"]], on=LLAVE)
pron["x_km"], pron["y_km"] = posiciones_km(pron)
pron = pron.rename(columns={"np_12m_futura": "real", "arps_determinista": "arps"})
pron_s = se.seudonimizar(pron)
se.verificar(pron_s, NOMBRES_REALES)
pron_s.to_parquet(APP / "pronosticos.parquet", index=False)

#historia mensual desde 2015 de los pozos del dataset
ids = df["Identificador"].unique()
prod = pd.read_parquet(INTERIM / "produccion_pozo_mes.parquet", columns=["Identificador", "fecha", "qo_bpd"])
hist = prod[prod["Identificador"].isin(ids) & (prod["fecha"] >= "2015-01-01")].copy()
hist["qo_bpd"] = hist["qo_bpd"].round(1)
hist_s = se.seudonimizar(hist)[["id_pozo", "fecha", "qo_bpd"]]
hist_s.to_parquet(APP / "historia.parquet", index=False)

#SHAP del modelo oficial (LightGBM, P50) para prueba y pronóstico: nos quedamos con las 6 variables que más mueven cada pronóstico
objeto = joblib.load(mo.DIR_MODELOS / "lightgbm.joblib")
pipeline = objeto.pipeline_ if hasattr(objeto, "pipeline_") else objeto
X = mo.tabla_X(df, "con_historial", "arboles")
filas = df.index[df["conjunto"].isin(["Prueba", "Pronóstico"])]
Xt = pd.DataFrame(pipeline.named_steps["preprocesar"].transform(X.loc[filas]), columns=pipeline.named_steps["preprocesar"].get_feature_names_out()).astype("float64")
valores = shap.TreeExplainer(pipeline.named_steps["modelo"]).shap_values(Xt)
orden = np.argsort(-np.abs(valores), axis=1)[:, :6]
nombres = np.array([etiqueta(c) for c in Xt.columns])
sh = pd.DataFrame({
    "Identificador": np.repeat(df.loc[filas, "Identificador"].to_numpy(), 6), "fecha_corte": np.repeat(df.loc[filas, "fecha_corte"].to_numpy(), 6),
    "variable": nombres[orden].ravel(), "efecto": np.take_along_axis(valores, orden, axis=1).ravel().round(4)})
sh_s = se.seudonimizar(sh)[["id_pozo", "fecha_corte", "variable", "efecto"]]
sh_s.to_parquet(APP / "explicacion.parquet", index=False)
importancia = pd.DataFrame({"variable": nombres, "efecto": np.abs(valores).mean(axis=0)}).groupby("variable", as_index=False)["efecto"].sum().sort_values("efecto", ascending=False)
importancia["porcentaje"] = (importancia["efecto"] / importancia["efecto"].sum() * 100).round(1)
importancia.to_csv(APP / "importancia_escenario1.csv", index=False, encoding="utf-8-sig")

for nombre in ["tabla_comparativa_escenario1.csv", "tabla_comparativa_escenario2.csv", "tabla_experimento_regional.csv"]:
    pd.read_csv(PROCESSED / nombre, encoding="utf-8-sig").to_csv(APP / nombre, index=False, encoding="utf-8-sig")

# ---- ESCENARIO 2: POZO TIPO ----
dpt = pd.read_parquet(PROCESSED / "dataset_pozo_tipo.parquet")
ppt = pd.read_parquet(PROCESSED / "pred_pozo_tipo.parquet")
assert (dpt["Identificador"].to_numpy() == ppt["Identificador"].to_numpy()).all()
tipo = dpt[["Identificador", "campo_id", "conjunto", "cuenca", "ubicacion", "latitud", "longitud", "anio_inicio", "qo_inicial", "np_m4_m15"]].copy()
tipo["p90"], tipo["p50"], tipo["p10"] = ppt["random_p90"].to_numpy(), ppt["random_p50"].to_numpy(), ppt["random_p10"].to_numpy()
tipo["analogos"], tipo["analogos_p90"], tipo["analogos_p10"] = ppt["analogos_p50"].to_numpy(), ppt["analogos_p90"].to_numpy(), ppt["analogos_p10"].to_numpy()
tipo["x_km"], tipo["y_km"] = posiciones_km(tipo)
tipo = tipo.rename(columns={"np_m4_m15": "real"})
tipo_s = se.seudonimizar(tipo)
se.verificar(tipo_s, NOMBRES_REALES)
tipo_s.to_parquet(APP / "pozo_tipo.parquet", index=False)

#modelo en vivo: Random Forest por cuantiles (el oficial del pozo tipo), con la misma configuración del notebook 08,
#entrenado con todos los pozos que ya tienen su respuesta completa (entrenamiento + prueba)
con_resp = dpt["np_m4_m15"].notnull().to_numpy()
Xp = car.preparar_X(dpt, pt.NUMERICAS["arboles"], pt.CATEGORICAS, pt.INDICADORES)
pre = car.construir_preprocesador(pt.NUMERICAS["arboles"], pt.CATEGORICAS, pt.INDICADORES, imputar=False, escalar=False, frecuencia_minima=15)
rf = RandomForestQuantileRegressor(n_estimators=300, min_samples_leaf=20, max_features=1.0, default_quantiles=0.5, n_jobs=-1, random_state=mo.SEMILLA)
modelo_tipo = mo.RespuestaRelativa(Pipeline([("preprocesar", pre), ("modelo", rf)]), columna="log_qo_inicial").fit(Xp[con_resp], dpt.loc[con_resp, "y_log"])
joblib.dump(modelo_tipo, APP / "modelo_pozo_tipo.joblib")

#perfiles para llenar el formulario del pozo tipo: valores típicos (medianas) por cuenca y formación, y por cuenca y provincia
#son agregados: aquí no hay ningún yacimiento ni campo individual
base = dpt[con_resp].copy()
num_geo = ["edad_ma"] + pt.GEOLOGICAS
perf_formacion = base.dropna(subset=["formacion_productora"]).groupby(["cuenca", "formacion_productora"]).agg(
    pozos=("Identificador", "size"), periodo=("periodo", lambda s: s.mode().iat[0] if s.notnull().any() else None),
    litologia_grupo=("litologia_grupo", lambda s: s.mode().iat[0] if s.notnull().any() else None), **{c: (c, "median") for c in num_geo},
    analogos_promedio=("np_m4_m15", "mean"), analogos_p90=("np_m4_m15", lambda s: s.quantile(0.10)), analogos_p50=("np_m4_m15", "median"), analogos_p10=("np_m4_m15", lambda s: s.quantile(0.90))).reset_index()
perf_formacion = perf_formacion[perf_formacion["pozos"] >= 5]
perf_formacion.to_parquet(APP / "perfil_formacion.parquet", index=False)
perf_zona = base.dropna(subset=["provincia_geologica"]).groupby(["cuenca", "provincia_geologica", "ubicacion"]).agg(
    pozos=("Identificador", "size"), latitud=("latitud", "median"), longitud=("longitud", "median"), prof_total_m=("prof_total_m", "median"), prof_vertical_m=("prof_vertical_m", "median"),
    log_reservas_1p_recuperables=("log_reservas_1p_recuperables", "median"), log_reservas_1p_remanentes=("log_reservas_1p_remanentes", "median"), fraccion_recuperada=("fraccion_recuperada", "median"),
    qo_inicial_mediana=("qo_inicial", "median"), qo_p10=("qo_inicial", lambda s: s.quantile(0.10)), qo_p90=("qo_inicial", lambda s: s.quantile(0.90))).reset_index()
perf_zona = perf_zona[perf_zona["pozos"] >= 5]
#la latitud y la longitud de la zona son un insumo interno del modelo (mediana de la zona); el tablero no las muestra
perf_zona.to_parquet(APP / "perfil_zona.parquet", index=False)
#qué formaciones son comunes en cada zona y con cuánto arrancan sus pozos: para ordenar el formulario y dar pistas (solo agregados)
zona_formacion = base.dropna(subset=["provincia_geologica", "formacion_productora"]).groupby(["cuenca", "provincia_geologica", "ubicacion", "formacion_productora"]).agg(
    pozos=("Identificador", "size"), qo_p10=("qo_inicial", lambda s: s.quantile(0.10)), qo_p50=("qo_inicial", "median"), qo_p90=("qo_inicial", lambda s: s.quantile(0.90)), prof_total_m=("prof_total_m", "median")).reset_index()
zona_formacion[zona_formacion["pozos"] >= 3].to_parquet(APP / "zona_formacion.parquet", index=False)
analogos_cuenca = base.groupby("cuenca")["np_m4_m15"].agg(pozos="size", analogos_promedio="mean", analogos_p90=lambda s: s.quantile(0.10), analogos_p50="median", analogos_p10=lambda s: s.quantile(0.90)).reset_index()
analogos_cuenca[analogos_cuenca["pozos"] >= 5].to_parquet(APP / "analogos_cuenca.parquet", index=False)

# ---- RESUMEN ----
meta = {
    "generado": pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"), "ultimo_mes_con_datos": "enero de 2025",
    "modelo_escenario1": "LightGBM global (cuantiles 0.10, 0.50 y 0.90)", "modelo_escenario2": "Random Forest por cuantiles",
    "pozos_escenario1": int(pron_s["id_pozo"].nunique()), "filas_escenario1": int(len(pron_s)), "pozos_escenario2": int(len(tipo_s)), "pozos_entrenamiento_pozo_tipo": int(con_resp.sum()),
}
json.dump(meta, open(APP / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("Archivos en data/app/:")
for f in sorted(APP.iterdir()):
    print(f"  {f.name:<38} {f.stat().st_size / 1e6:7.2f} MB")
print("Verificación de seudonimización: sin nombres reales, identificadores ni coordenadas en las tablas por pozo.")
print("Columnas de pronosticos.parquet:", list(pron_s.columns))
