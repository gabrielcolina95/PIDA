"""Piezas comunes de los modelos del escenario 1 (pozos con historial): datos, validación temporal, pipeline, cuantiles y guardado.
La respuesta se entrena en log1p y todo error se mide en barriles, después de expm1."""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from . import caracteristicas as car
from . import metricas

RAIZ = Path(__file__).resolve().parents[1]
PROCESSED = RAIZ / "data" / "processed"
DIR_MODELOS = RAIZ / "data" / "models"
SEMILLA = 20261129


def cargar_datos():
    """Regresa (df, entrenamiento, prueba, pronostico): el dataset y las máscaras de cada conjunto."""
    df = pd.read_parquet(PROCESSED / "dataset_modelo.parquet")
    return df, (df["conjunto"] == "Entrenamiento").to_numpy(), (df["conjunto"] == "Prueba").to_numpy(), (df["conjunto"] == "Pronóstico").to_numpy()


def particion_temporal(fechas_corte):
    """Validación temporal con ventana expansiva; regresa la lista de (índices de entrenamiento, índices de validación) para scikit-learn."""
    #cada pliegue entrena con todos los cortes hasta el año t y valida con el t + 1:
    #(2017 -> 2018), (2017-2018 -> 2019), (2017-2019 -> 2020) y (2017-2020 -> 2021)
    #así nunca validamos con datos anteriores a los de entrenamiento. fechas_corte va en el mismo orden que X
    fechas = pd.Series(pd.to_datetime(np.asarray(fechas_corte))).reset_index(drop=True)
    cortes = sorted(fechas.unique())
    return [(np.flatnonzero((fechas < c).to_numpy()), np.flatnonzero((fechas == c).to_numpy())) for c in cortes[1:]]


def _wape_barriles(y_log_real, y_log_pred):
    return metricas.wape(car.a_barriles(y_log_real), car.a_barriles(y_log_pred))


#para GridSearchCV / RandomizedSearchCV: scikit-learn maximiza, por eso el WAPE entra con signo negativo
puntaje_wape = make_scorer(_wape_barriles, greater_is_better=False)


def variables_modelo(escenario="con_historial", tipo="arboles"):
    """Regresa (numéricas, categóricas, indicadores) del escenario y tipo de modelo."""
    indicadores = car.INDICADORES if escenario == "con_historial" else ["sin_reserva", "sin_yacimiento", "coord_aproximada"]
    return car.VARIABLES[escenario][tipo], car.CATEGORICAS, indicadores


def construir_pipeline(modelo, escenario="con_historial", tipo="arboles", numericas=None, imputar=None):
    """Arma el `Pipeline` = preprocesador (`ColumnTransformer`) + modelo."""
    #tipo "lineal": imputa con la mediana por cuenca y estandariza. tipo "arboles": deja los vacíos
    #(con imputar=True los imputa con la mediana por cuenca, sin estandarizar)
    num, cat, ind = variables_modelo(escenario, tipo)
    num = list(numericas) if numericas is not None else num
    lineal = tipo == "lineal"
    pre = car.construir_preprocesador(num, cat, ind, imputar=lineal if imputar is None else imputar, escalar=lineal)
    return Pipeline([("preprocesar", pre), ("modelo", modelo)])


def tabla_X(df, escenario="con_historial", tipo="arboles", numericas=None):
    """Regresa la tabla de entrada del pipeline para un escenario y tipo de modelo."""
    num, cat, ind = variables_modelo(escenario, tipo)
    return car.preparar_X(df, list(numericas) if numericas is not None else num, cat, ind)


def validar_temporal(pipeline, X, y_log, fechas_corte):
    """Regresa una tabla con el WAPE en barriles de cada pliegue de la validación temporal."""
    filas = []
    fechas = pd.Series(pd.to_datetime(np.asarray(fechas_corte)))
    for ent, val in particion_temporal(fechas_corte):
        m = clone(pipeline).fit(X.iloc[ent], y_log.iloc[ent])
        pred = car.a_barriles(m.predict(X.iloc[val]))
        real = car.a_barriles(y_log.iloc[val])
        filas.append({"entrena hasta": fechas.iloc[ent].max().year, "valida con": fechas.iloc[val].iloc[0].year, "filas de entrenamiento": len(ent),
                      "filas de validación": len(val), "WAPE %": metricas.wape(real, pred) * 100, "sesgo %": metricas.sesgo(real, pred) * 100})
    return pd.DataFrame(filas)


def ajustar_cuantiles(pipeline_de, X_ent, y_ent, cuantiles=(0.10, 0.50, 0.90)):
    """Ajusta un pipeline por cuantil (`pipeline_de(cuantil)` lo regresa sin ajustar); regresa ({cuantil: pipeline ajustado}, segundos)."""
    #el log conserva el orden: el cuantil de log1p(y) regresado con expm1 es el cuantil de y, así que los escenarios se pueden entrenar en log
    inicio = time.time()
    modelos = {q: pipeline_de(q).fit(X_ent, y_ent) for q in cuantiles}
    return modelos, time.time() - inicio


def escenarios(modelos_cuantil, X):
    """Regresa (tabla con p90, p50 y p10 en barriles, fracción de filas donde se cruzaban); si se cruzan, los ordena."""
    #convención PRMS: P90 = cuantil 0.10
    crudo = np.column_stack([car.a_barriles(modelos_cuantil[q].predict(X)) for q in sorted(modelos_cuantil)])
    cruzados = (np.diff(crudo, axis=1) < 0).any(axis=1).mean()
    ordenado = np.sort(crudo, axis=1)
    return pd.DataFrame(ordenado, columns=["p90", "p50", "p10"], index=X.index), cruzados


def guardar_resultado(nombre, df, pred, escenarios_df=None, segundos_busqueda=np.nan, segundos_entrenamiento=np.nan, hiperparametros=None, modelo=None, extra=None):
    """Guarda los pronósticos de un modelo (todas las filas del dataset), sus tiempos y, si se pasa, el modelo ajustado."""
    #pred: pronóstico central en barriles, alineado con df. escenarios_df: tabla con p90, p50 y p10
    PROCESSED.mkdir(parents=True, exist_ok=True)
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    out = df[["Identificador", "fecha_corte", "conjunto"]].copy()
    out["pred"] = np.asarray(pred, dtype="float64")
    if escenarios_df is not None:
        out[["p90", "p50", "p10"]] = escenarios_df[["p90", "p50", "p10"]].to_numpy()
    out.to_parquet(PROCESSED / f"pred_{nombre}.parquet", index=False)
    info = {"modelo": nombre, "segundos_busqueda": float(segundos_busqueda), "segundos_entrenamiento": float(segundos_entrenamiento),
            "hiperparametros": {k: (v.item() if hasattr(v, "item") else v) for k, v in (hiperparametros or {}).items()}, **(extra or {})}
    json.dump(info, open(PROCESSED / f"pred_{nombre}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if modelo is not None:
        joblib.dump(modelo, DIR_MODELOS / f"{nombre}.joblib")
    return out


def resumen_conjuntos(df, pred, p90=None, p10=None):
    """Regresa las métricas del proyecto en entrenamiento y en prueba, para un pronóstico alineado con df."""
    filas = {}
    for conjunto in ["Entrenamiento", "Prueba"]:
        m = (df["conjunto"] == conjunto).to_numpy()
        esc = {} if p90 is None else dict(p90=np.asarray(p90)[m], p10=np.asarray(p10)[m])
        filas[conjunto] = metricas.resumen(df.loc[m, "np_12m_futura"], np.asarray(pred)[m], campo=df.loc[m, "campo_id"].fillna("sin campo"), **esc)
    return pd.DataFrame(filas).T


class RespuestaRelativa(BaseEstimator, RegressorMixin):
    """Entrena el pipeline con la respuesta relativa al último gasto del pozo; la salida sigue siendo y_log."""

    def __init__(self, pipeline, columna="log_qo_ultimo"):
        self.pipeline = pipeline
        self.columna = columna

    def _base(self, X):
        #la base es log1p(qo_ultimo x 365): "seguir igual que el último mes"
        return np.log1p(np.expm1(X[self.columna].to_numpy(dtype="float64")) * 365.0)

    def fit(self, X, y, **params):
        #el modelo de adentro aprende y_log - base, o sea cuánto se va a desviar el pozo de seguir igual
        #esto ayuda a los árboles, que no extrapolan bien el nivel de producción
        self.pipeline_ = clone(self.pipeline).fit(X, np.asarray(y, dtype="float64") - self._base(X), **params)
        return self

    def predict(self, X, **params):
        pred = self.pipeline_.predict(X, **params)
        base = self._base(X)
        #al predecir le volvemos a sumar la base
        return pred + (base[:, None] if np.ndim(pred) == 2 else base)


def buscar_hiperparametros(estimador, espacio, X, y_log, fechas_corte, n_iter=20, semilla=SEMILLA, n_jobs=1):
    """Búsqueda aleatoria de hiperparámetros con la validación temporal y el WAPE en barriles; regresa (búsqueda ajustada, segundos, tabla con las mejores)."""
    inicio = time.time()
    busqueda = RandomizedSearchCV(estimador, espacio, n_iter=n_iter, cv=particion_temporal(fechas_corte), scoring=puntaje_wape,
                                  random_state=semilla, n_jobs=n_jobs, refit=False)
    busqueda.fit(X, y_log)
    segundos = time.time() - inicio
    r = pd.DataFrame(busqueda.cv_results_)
    tabla = pd.DataFrame({"WAPE de validación %": -r["mean_test_score"] * 100, "desviación entre pliegues": r["std_test_score"] * 100,
                          **{c.replace("param_", "").split("__")[-1]: r[c] for c in r.columns if c.startswith("param_")}}).sort_values("WAPE de validación %").reset_index(drop=True)
    return busqueda, segundos, tabla
