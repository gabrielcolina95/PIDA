"""Ingeniería de características del dataset pozo-fecha de corte: logaritmos, razones, target encoding sin fuga, imputación y el preprocesador."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RESPUESTA = "np_12m_futura"
RESPUESTA_LOG = "y_log"   # log1p(np_12m_futura): con esta se entrena

#variables muy asimétricas, entran en logaritmo: log1p(x) = ln(1 + x)
A_LOGARITMO = ["qo_inicial", "qo_ultimo", "qo_prom_3m", "qo_prom_12m", "np_acumulada", "rga",
               "reservas_1p_recuperables", "reservas_1p_remanentes", "edad_pozo",
               "qo_lag_2", "qo_lag_3", "qo_lag_6", "qo_lag_12", "permeabilidad_md"]

#formacion_productora no va aquí: son 45 categorías y entra con target encoding (formacion_te)
CATEGORICAS = ["cuenca", "ubicacion", "provincia_geologica", "periodo", "litologia_grupo"]

#bloque geológico (propiedades originales del yacimiento principal del campo)
GEOLOGICAS = ["porosidad_pct", "log_permeabilidad_md", "api", "profundidad_media_m", "presion_inicial_kgcm2", "temperatura_c"]
REZAGOS = ["log_qo_lag_2", "log_qo_lag_3", "log_qo_lag_6", "log_qo_lag_12"]
INDICADORES = ["sin_reserva", "sin_yacimiento", "sin_tendencia", "coord_aproximada"]

# ---- VARIABLES POR ESCENARIO ----
#los árboles aceptan vacíos y no les afecta la multicolinealidad;
#la regresión lineal usa el subconjunto que pasa la revisión de correlación y VIF
VARIABLES = {
    "con_historial": {
        "arboles": ["log_qo_ultimo", "log_qo_prom_3m", "log_qo_prom_12m", "log_qo_inicial", "razon_ult_3m", "razon_3m_12m", "razon_12m_inicial",
                    "tendencia_12m", "meses_cerrado_12m", "log_edad_pozo", "log_np_acumulada", "log_rga", "corte_agua",
                    "log_reservas_1p_recuperables", "log_reservas_1p_remanentes", "fraccion_recuperada", "edad_ma", "latitud", "longitud",
                    "campo_te", "campo_n_previo", "formacion_te"] + REZAGOS + GEOLOGICAS,
        "lineal": ["log_qo_prom_12m", "razon_ult_3m", "razon_3m_12m", "razon_12m_inicial", "tendencia_12m", "meses_cerrado_12m",
                   "log_edad_pozo", "log_rga", "corte_agua", "log_reservas_1p_recuperables", "fraccion_recuperada", "edad_ma",
                   "latitud", "campo_te"],   # sin longitud (r = 0.89 con campo_te, VIF de 14.7), sin rezagos (repiten el nivel) y sin formacion_te (r alta con campo_te)
    },
    #pozo tipo: campo nuevo, sin historial de producción. No lleva campo (ni su target encoding) ni variables de historial
    "pozo_tipo": {
        "arboles": ["log_qo_inicial", "log_reservas_1p_recuperables", "log_reservas_1p_remanentes", "fraccion_recuperada", "edad_ma", "latitud", "longitud"] + GEOLOGICAS,
        "lineal": ["log_qo_inicial", "log_reservas_1p_recuperables", "fraccion_recuperada", "edad_ma", "latitud", "longitud"],
    },
}


def agregar_transformaciones(df):
    """Agrega los logaritmos (`log_<variable>`), las razones, el indicador `sin_tendencia` y la respuesta en log (`y_log`)."""
    out = df.copy()
    for v in A_LOGARITMO:
        out[f"log_{v}"] = np.log1p(out[v].astype("float64"))
    #razones en log (0 = sin cambio, negativa = baja): separan el nivel de producción de su forma
    #por ejemplo razon_ult_3m = ln((qo_ultimo + 1) / (qo_prom_3m + 1))
    out["razon_ult_3m"] = out["log_qo_ultimo"] - out["log_qo_prom_3m"]
    out["razon_3m_12m"] = out["log_qo_prom_3m"] - out["log_qo_prom_12m"]
    out["razon_12m_inicial"] = out["log_qo_prom_12m"] - out["log_qo_inicial"]
    out["sin_tendencia"] = out["tendencia_12m"].isnull()
    #y_log = log1p(np_12m_futura): el pronóstico se regresa a barriles con expm1
    if RESPUESTA in out:
        out[RESPUESTA_LOG] = np.log1p(out[RESPUESTA])
    return out


def a_barriles(y_log):
    """Regresa a barriles una predicción hecha en log1p, sin dejar negativos."""
    return np.clip(np.expm1(y_log), 0, None)


def target_encoding_temporal(historia, filas, col="campo_id", y=RESPUESTA_LOG, suavizado=10, horizonte=12):
    """Target encoding de `col` sin fuga; regresa `<col>_te`, `<col>_n_previo` y `<col>_te_corte_max`, alineados con `filas`."""
    nombre = col.replace("_id", "")
    partes = []
    for corte, grupo in filas.groupby("fecha_corte"):
        #ANTI-FUGA: para un corte c solo vemos cortes <= c - horizonte, que son los que ya tenían su respuesta completa en esa fecha
        limite = corte - pd.DateOffset(months=horizonte)
        h = historia[(historia["fecha_corte"] <= limite) & historia[y].notnull()]
        media = h[y].mean()
        est = h.groupby(col)[y].agg(["sum", "count"])
        suma = grupo[col].map(est["sum"]).fillna(0.0)
        n = grupo[col].map(est["count"]).fillna(0.0)
        #promedio suavizado hacia la media general: (suma de y del grupo + suavizado * media) / (n del grupo + suavizado)
        #los grupos sin historia se quedan con la media general
        #_te_corte_max es el corte más reciente que se usó, para verificar que no hay fuga
        partes.append(pd.DataFrame({
            f"{nombre}_te": (suma + suavizado * media) / (n + suavizado),
            f"{nombre}_n_previo": n.astype("int64"),
            f"{nombre}_te_corte_max": h["fecha_corte"].max(),
        }, index=grupo.index))
    return pd.concat(partes).reindex(filas.index)


class ImputadorMedianaPorGrupo(BaseEstimator, TransformerMixin):
    """Imputa los vacíos de las numéricas con la mediana de su grupo (la cuenca); las medianas se aprenden en `fit`, solo con entrenamiento."""

    def __init__(self, grupo="cuenca"):
        self.grupo = grupo

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columnas_ = [c for c in X.columns if c != self.grupo]
        self.medianas_grupo_ = X.groupby(self.grupo)[self.columnas_].median()
        self.medianas_ = X[self.columnas_].median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = X[self.columnas_].astype("float64").copy()
        #si el grupo no tiene datos de esa columna usamos la mediana general. La columna del grupo ya no sale
        for c in self.columnas_:
            por_grupo = X[self.grupo].map(self.medianas_grupo_[c])
            out[c] = out[c].fillna(por_grupo).fillna(self.medianas_[c])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columnas_, dtype=object)


def construir_preprocesador(numericas, categoricas=(), indicadores=(), imputar=True, escalar=True, grupo="cuenca", frecuencia_minima=50):
    """Arma el `ColumnTransformer` de un modelo: numéricas, categóricas e indicadores."""
    #numéricas: mediana por cuenca (si imputar) y estandarizadas (si escalar)
    #para Ridge van las dos; para los árboles ninguna, porque aceptan vacíos
    pasos = []
    if imputar:
        pasos.append(("imputar", ImputadorMedianaPorGrupo(grupo)))
    if escalar:
        pasos.append(("escalar", StandardScaler()))
    cols_num = list(numericas) + ([grupo] if imputar else [])
    transformadores = [("num", Pipeline(pasos) if pasos else "passthrough", cols_num)]
    #categóricas en one-hot: los vacíos son 'Sin dato', las de menos de frecuencia_minima filas se agrupan y las desconocidas se ignoran
    if len(categoricas):
        transformadores.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=frecuencia_minima, sparse_output=False), list(categoricas)))
    #los indicadores son booleanos, pasan como 0 / 1
    if len(indicadores):
        transformadores.append(("ind", "passthrough", list(indicadores)))
    return ColumnTransformer(transformers=transformadores, verbose_feature_names_out=False)


def preparar_X(df, numericas, categoricas=(), indicadores=()):
    """Regresa la tabla de entrada del preprocesador: categóricas sin vacíos e indicadores como enteros."""
    cols = list(dict.fromkeys(list(numericas) + list(categoricas) + list(indicadores) + ["cuenca"]))
    X = df[cols].copy()
    for c in set(categoricas) | {"cuenca"}:
        X[c] = X[c].astype("object").where(X[c].notnull(), "Sin dato").astype(str)
    for c in indicadores:
        X[c] = X[c].astype("int64")
    return X
