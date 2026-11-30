"""Escenario 2: pozo tipo (pozos nuevos, sin historial).

Una fila por pozo. Se pronostica la producción de los meses 4 a 15 del pozo con lo que se
conoce al terminar su mes 3: el gasto inicial (máximo de los meses 1 a 3) y atributos
estáticos (geología, profundidad, trayectoria, ubicación y reservas del campo).

- `construir_dataset`: arma el dataset a partir de la producción mensual.
- `LineaBaseAnalogos`: el pozo tipo convencional, promedio de los pozos análogos de la
  misma formación y cuenca.
- `VARIABLES`: listas de variables del escenario.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

RESPUESTA = "np_m4_m15"
GEOLOGICAS = ["porosidad_pct", "log_permeabilidad_md", "api", "profundidad_media_m", "presion_inicial_kgcm2", "temperatura_c"]
NUMERICAS = {
    "arboles": ["log_qo_inicial", "prof_total_m", "prof_vertical_m", "latitud", "longitud", "edad_ma",
                "log_reservas_1p_recuperables", "log_reservas_1p_remanentes", "fraccion_recuperada"] + GEOLOGICAS,
    "lineal": ["log_qo_inicial", "prof_total_m", "latitud", "longitud", "edad_ma", "log_reservas_1p_recuperables", "fraccion_recuperada"],
}
CATEGORICAS = ["cuenca", "ubicacion", "provincia_geologica", "periodo", "litologia_grupo", "trayectoria_grupo", "formacion_productora"]
INDICADORES = ["sin_reserva", "sin_yacimiento", "coord_aproximada"]

TRAYECTORIA = {"VERTICAL": "Vertical", "HORIZONTAL": "Horizontal", "DIRECCIONAL": "Direccional", "DIRECCIONAL J": "Direccional",
               "DIRECCIONAL S": "Direccional", "DESVIADO": "Direccional"}


def construir_dataset(prod, ultimo_mes_con_datos, inicio_desde="2017-01-01", inicio_hasta="2024-12-01",
                      col_id="Identificador", col_fecha="fecha", col_qo="qo_bpd"):
    """Una fila por pozo nuevo, con su gasto inicial y su respuesta.

    - Mes 1: el primer mes con producción de aceite del pozo.
    - `qo_inicial`: el mayor gasto de los meses 1 a 3 (hace de prueba de terminación).
    - `np_m4_m15`: aceite de los meses 4 a 15 (bbl). Mes ausente = cero. Queda vacía si esos
      12 meses no caben completos en los datos.
    - `fecha_pronostico`: primer día del mes 4. Todo predictor debe ser anterior a esa fecha.

    Solo entran pozos cuyo mes 1 está entre `inicio_desde` e `inicio_hasta` y que ya tienen
    sus meses 1 a 3 dentro de los datos.
    """
    ultimo = pd.Timestamp(ultimo_mes_con_datos)
    d = prod[[col_id, col_fecha, col_qo]].copy()
    d[col_qo] = d[col_qo].astype("float64")
    inicio = d[d[col_qo] > 0].groupby(col_id)[col_fecha].min().rename("mes_inicio")
    inicio = inicio[(inicio >= pd.Timestamp(inicio_desde)) & (inicio <= pd.Timestamp(inicio_hasta))]
    d = d.merge(inicio, left_on=col_id, right_index=True)
    d["m"] = (d[col_fecha].dt.year - d["mes_inicio"].dt.year) * 12 + (d[col_fecha].dt.month - d["mes_inicio"].dt.month) + 1   # 1 = mes de inicio
    d["vol"] = d[col_qo] * d[col_fecha].dt.days_in_month

    out = inicio.to_frame()
    out["qo_inicial"] = d[d["m"].between(1, 3)].groupby(col_id)[col_qo].max()
    out["meses_con_aceite_1_3"] = d[d["m"].between(1, 3) & (d[col_qo] > 0)].groupby(col_id).size()
    out[RESPUESTA] = d[d["m"].between(4, 15)].groupby(col_id)["vol"].sum()
    out[RESPUESTA] = out[RESPUESTA].fillna(0.0)                       # sin filas en los meses 4 a 15 = produjo cero
    out["fecha_pronostico"] = out["mes_inicio"] + pd.DateOffset(months=3)
    fin_respuesta = out["mes_inicio"] + pd.DateOffset(months=14)       # mes 15
    out.loc[fin_respuesta > ultimo, RESPUESTA] = np.nan                # respuesta incompleta: pozo por pronosticar
    out = out[out["mes_inicio"] + pd.DateOffset(months=2) <= ultimo]   # ya tiene sus meses 1 a 3
    out["anio_inicio"] = out["mes_inicio"].dt.year
    return out.reset_index()


class LineaBaseAnalogos(BaseEstimator, RegressorMixin):
    """Pozo tipo convencional: promedio de los pozos análogos de la misma formación y cuenca.

    Si el grupo (formación + cuenca) tiene menos de `minimo` pozos de entrenamiento, se usa
    la cuenca; si tampoco alcanza, todos los pozos. `predict` regresa el promedio (bbl);
    `escenarios` regresa los cuantiles 0.10, 0.50 y 0.90 de los análogos (P90, P50 y P10).
    """

    def __init__(self, minimo=5):
        self.minimo = minimo

    def fit(self, X, y):
        t = pd.DataFrame({"formacion": X["formacion_productora"].to_numpy(), "cuenca": X["cuenca"].to_numpy(), "y": np.asarray(y, dtype="float64")})
        self.grupos_ = {k: g["y"].to_numpy() for k, g in t.groupby(["formacion", "cuenca"]) if len(g) >= self.minimo}
        self.cuencas_ = {k: g["y"].to_numpy() for k, g in t.groupby("cuenca") if len(g) >= self.minimo}
        self.todos_ = t["y"].to_numpy()
        return self

    def _analogos(self, formacion, cuenca):
        if (formacion, cuenca) in self.grupos_:
            return self.grupos_[(formacion, cuenca)], "formación y cuenca"
        if cuenca in self.cuencas_:
            return self.cuencas_[cuenca], "cuenca"
        return self.todos_, "todos"

    def predict(self, X):
        return np.array([self._analogos(f, c)[0].mean() for f, c in zip(X["formacion_productora"], X["cuenca"])])

    def escenarios(self, X):
        q = np.array([np.quantile(self._analogos(f, c)[0], [0.10, 0.50, 0.90]) for f, c in zip(X["formacion_productora"], X["cuenca"])])
        return pd.DataFrame(q, columns=["p90", "p50", "p10"], index=X.index)

    def nivel(self, X):
        """De qué grupo salió el análogo de cada pozo."""
        return pd.Series([self._analogos(f, c)[1] for f, c in zip(X["formacion_productora"], X["cuenca"])], index=X.index)
