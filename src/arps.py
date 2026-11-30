"""Línea base: declinación de Arps por pozo.

    q(t) = qi / (1 + b * Di * t) ** (1 / b)

con b entre 0 y 1: b = 0 es declinación exponencial, 0 < b < 1 hiperbólica y b = 1 armónica.

- `ajustar_arps`: ajusta qi, Di y b a los meses con producción de la ventana de ajuste.
- `pronosticar_corte`: ajusta todos los pozos de una fecha de corte y pronostica el aceite
  de los 12 meses siguientes, con escenarios P90 / P50 / P10 por bootstrap de residuales.

Bootstrap (método estándar, `metodo="reajuste"`): en cada réplica se arma un historial
sintético (curva ajustada + residuales remuestreados por bloques), se **reajusta** la curva
y se pronostica. Así los escenarios reflejan la incertidumbre de los parámetros del ajuste.
Limitación: solo captura la incertidumbre del ajuste; no contempla cierres, reparaciones ni
cambios de comportamiento del pozo.

Solo se usa la producción anterior al corte.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

B_MIN = 1e-6

# Malla de (b, Di) para reajustar las réplicas del bootstrap. Para cada pareja, el qi óptimo
# (en logaritmo) tiene forma cerrada, así que el reajuste de las 100 réplicas es una sola operación matricial.
_MALLA_B, _MALLA_DI = np.meshgrid(np.linspace(0.0, 1.0, 11), np.concatenate([[0.0], np.geomspace(1e-3, 2.0, 60)]), indexing="ij")
_MALLA_B, _MALLA_DI = _MALLA_B.ravel(), _MALLA_DI.ravel()


def _caida_log(t):
    """Matriz (parejas de la malla x tiempos) con ln(qi / q(t)): la caída en logaritmo de cada curva de la malla."""
    t = np.asarray(t, dtype="float64")[None, :]
    b, di = _MALLA_B[:, None], _MALLA_DI[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        hiperbolica = np.log1p(b * di * t) / np.where(b < B_MIN, 1.0, b)
    return np.where(b < B_MIN, di * t, hiperbolica)


def _reajustar_en_malla(t, lq_replicas, t_futuro):
    """Reajusta cada réplica (filas de `lq_replicas`, en logaritmo) y regresa su gasto pronosticado en `t_futuro`.

    Para cada pareja (b, Di) de la malla, ln(qi) óptimo es el promedio de ln(q) + caída; se elige la pareja de
    menor suma de cuadrados.
    """
    caida = _caida_log(t)                                         # (parejas, n)
    z = lq_replicas[:, None, :] + caida[None, :, :]               # (réplicas, parejas, n)
    ln_qi = z.mean(axis=2)
    sse = ((z - ln_qi[:, :, None]) ** 2).sum(axis=2)
    mejor = sse.argmin(axis=1)
    filas = np.arange(len(mejor))
    return np.exp(ln_qi[filas, mejor][:, None] - _caida_log(t_futuro)[mejor])   # (réplicas, horizonte)


def q_arps(t, qi, di, b):
    """Gasto de Arps en el tiempo t (meses). Con b cercano a cero usa la forma exponencial."""
    t = np.asarray(t, dtype="float64")
    if b < B_MIN:
        return qi * np.exp(-di * t)
    return qi / np.power(1.0 + b * di * t, 1.0 / b)


def ajustar_arps(t, q, min_puntos=3):
    """Ajusta qi, Di y b por mínimos cuadrados sobre el logaritmo del gasto.

    t: meses desde el inicio de la ventana; q: gasto (bpd). Solo se pasan los meses con
    producción (los meses cerrados no entran al ajuste, pero sí cuentan en el tiempo).
    Límites: qi > 0; 0 <= Di <= 2 por mes (no se permite que el gasto crezca); 0 <= b <= 1.

    Se ajusta en logaritmo para que el error sea relativo y los residuales sirvan para
    el bootstrap. Regresa (qi, Di, b, residuales en logaritmo) o None si hay menos de
    `min_puntos` meses con producción.
    """
    t, q = np.asarray(t, dtype="float64"), np.asarray(q, dtype="float64")
    if len(q) < min_puntos:
        return None
    lq = np.log(q)
    # Arranque: declinación exponencial por regresión lineal de ln(q) contra t
    pendiente, ordenada = np.polyfit(t, lq, 1) if np.ptp(t) > 0 else (0.0, lq.mean())
    x0 = [np.clip(ordenada, lq.min() - 2, lq.max() + 2), np.clip(-pendiente, 1e-4, 1.9), 0.5]

    def residuales(x):
        return np.log(np.maximum(q_arps(t, np.exp(x[0]), x[1], x[2]), 1e-12)) - lq

    sol = least_squares(residuales, x0, bounds=([lq.min() - 5, 0.0, 0.0], [lq.max() + 5, 2.0, 1.0]), loss="soft_l1", f_scale=0.5)
    return float(np.exp(sol.x[0])), float(sol.x[1]), float(sol.x[2]), -residuales(sol.x)   # residual = ln(q real) - ln(q ajustado)


def _pronostico_pozo(q_ventana, dias_futuro, n_bootstrap, bloque, rng, min_puntos, metodo="reajuste"):
    """Ajuste y pronóstico de un pozo. `q_ventana` trae un valor por mes de la ventana (0 = cerrado)."""
    n = len(q_ventana)
    produce = q_ventana > 0
    t_futuro = np.arange(n, n + len(dias_futuro))
    ajuste = ajustar_arps(np.arange(n)[produce], q_ventana[produce], min_puntos)
    if ajuste is None:
        # Sin puntos suficientes: se mantiene el promedio de los meses con producción
        q_fut = np.full(len(dias_futuro), q_ventana[produce].mean() if produce.any() else 0.0)
        np_det = float((q_fut * dias_futuro).sum())
        return {"qi": np.nan, "di": np.nan, "b": np.nan, "n_puntos": int(produce.sum()), "np_arps": np_det, "p90": np_det, "p50": np_det, "p10": np_det}
    qi, di, b, res = ajuste
    q_fut = q_arps(t_futuro, qi, di, b)
    np_det = float((q_fut * dias_futuro).sum())
    # Bootstrap por bloques de los residuales (en logaritmo): se toman tramos consecutivos para
    # conservar que los errores de meses vecinos se parecen.
    m, h = len(res), len(dias_futuro)
    largo = m if metodo == "reajuste" else h
    n_bloques = int(np.ceil(largo / bloque))
    inicios = rng.integers(0, m, size=(n_bootstrap, n_bloques))
    indices = (inicios[:, :, None] + np.arange(bloque)[None, None, :]) % m
    e = res[indices.reshape(n_bootstrap, -1)[:, :largo]]
    if metodo == "reajuste":
        # Método estándar: historial sintético = curva ajustada + residuales remuestreados -> reajuste -> pronóstico
        t_obs = np.arange(n)[produce]
        lq_sintetico = np.log(q_arps(t_obs, qi, di, b))[None, :] + e
        simulado = (_reajustar_en_malla(t_obs, lq_sintetico, t_futuro) * dias_futuro[None, :]).sum(axis=1)
    else:
        # Método anterior ("residuales"): la curva queda fija y solo se le suma ruido a los 12 meses futuros
        simulado = (q_fut[None, :] * np.exp(e) * dias_futuro[None, :]).sum(axis=1)
    p90, p50, p10 = np.quantile(simulado, [0.10, 0.50, 0.90])   # convención PRMS: P90 es el cuantil 0.10
    return {"qi": qi, "di": di, "b": b, "n_puntos": int(produce.sum()), "np_arps": np_det, "p90": float(p90), "p50": float(p50), "p10": float(p10)}


def pronosticar_corte(prod, corte, pozos, ventana=12, horizonte=12, n_bootstrap=100, bloque=6, min_puntos=3, semilla=0,
                      metodo="reajuste", col_id="Identificador", col_fecha="fecha", col_qo="qo_bpd"):
    """Arps para todos los pozos de una fecha de corte.

    prod: producción mensual en formato largo (mes ausente = cero).
    corte: primer día del mes de corte. Solo se usan filas con fecha < corte.
    pozos: identificadores de los pozos a pronosticar.
    ventana: meses previos al corte que se usan para el ajuste (o los que tenga el pozo).
    metodo: "reajuste" (bootstrap estándar, reajusta la curva en cada réplica) o "residuales"
        (la curva queda fija y solo se suma ruido al pronóstico).

    Regresa una fila por pozo con qi, Di, b, n_puntos (meses con producción en la ventana),
    `np_arps` (pronóstico determinista, bbl), `p90`, `p50`, `p10` y `factor_operacion`
    (fracción de los últimos 12 meses con producción, para la variante con factor de operación).
    """
    corte = pd.Timestamp(corte)
    inicio = corte - pd.DateOffset(months=ventana)
    d = prod.loc[(prod[col_fecha] >= inicio) & (prod[col_fecha] < corte) & prod[col_id].isin(pozos), [col_id, col_fecha, col_qo]]
    meses = pd.date_range(inicio, periods=ventana, freq="MS")
    ancho = d.pivot_table(index=col_id, columns=col_fecha, values=col_qo, aggfunc="sum").reindex(index=pd.Index(pozos, name=col_id), columns=meses).fillna(0.0)
    primer_mes = prod.loc[(prod[col_fecha] < corte) & prod[col_id].isin(pozos)].groupby(col_id)[col_fecha].min().reindex(ancho.index)
    dias_futuro = pd.date_range(corte, periods=horizonte, freq="MS").days_in_month.to_numpy(dtype="float64")

    rng = np.random.default_rng(semilla)
    filas = []
    for pozo, q in zip(ancho.index, ancho.to_numpy(dtype="float64")):
        # La ventana empieza en el primer mes del pozo si es más reciente que el inicio de la ventana
        desde = max(0, (primer_mes[pozo].year - inicio.year) * 12 + primer_mes[pozo].month - inicio.month) if pd.notnull(primer_mes[pozo]) else 0
        q = q[desde:]
        r = _pronostico_pozo(q, dias_futuro, n_bootstrap, bloque, rng, min_puntos, metodo)
        ultimos = q[-12:]
        r["factor_operacion"] = float((ultimos > 0).mean())
        r[col_id] = pozo
        filas.append(r)
    out = pd.DataFrame(filas).set_index(col_id)
    out.insert(0, "fecha_corte", corte)
    return out
