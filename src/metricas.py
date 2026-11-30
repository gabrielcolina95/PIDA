"""Métricas del proyecto (AGENTS.md, sección 6). Todas se calculan en barriles.

Convención PRMS de los escenarios: P90 es el conservador (cuantil 0.10), P50 el medio
y P10 el optimista (cuantil 0.90).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


def wape(real, pronostico):
    """Error absoluto ponderado: suma de |real - pronóstico| entre la suma de lo real."""
    real, pronostico = np.asarray(real, dtype="float64"), np.asarray(pronostico, dtype="float64")
    return np.abs(real - pronostico).sum() / real.sum()


def sesgo(real, pronostico):
    """Suma de pronósticos entre suma de lo real, menos 1 (0.05 = pronostica 5% de más)."""
    return np.asarray(pronostico, dtype="float64").sum() / np.asarray(real, dtype="float64").sum() - 1


def sesgo_por_campo(real, pronostico, campo, tolerancia=0.10):
    """Sesgo de cada campo y qué parte cumple el criterio de ±10%.

    Regresa (tabla por campo, % de campos dentro de la tolerancia, % del aceite real que
    está en campos dentro de la tolerancia). Solo cuentan los campos con producción real.
    """
    t = pd.DataFrame({"real": np.asarray(real, dtype="float64"), "pronostico": np.asarray(pronostico, dtype="float64"), "campo": np.asarray(campo)})
    g = t.groupby("campo")[["real", "pronostico"]].sum()
    g = g[g["real"] > 0]
    g["sesgo"] = g["pronostico"] / g["real"] - 1
    dentro = g["sesgo"].abs() <= tolerancia
    return g, dentro.mean() * 100, g.loc[dentro, "real"].sum() / g["real"].sum() * 100


def cobertura(real, p90, p10):
    """Fracción de valores reales dentro del rango P90-P10 (meta: 75% a 85%)."""
    real = np.asarray(real, dtype="float64")
    return ((real >= np.asarray(p90)) & (real <= np.asarray(p10))).mean()


def pinball(real, pronostico, cuantil):
    """Pinball loss promedio de un cuantil (bbl)."""
    d = np.asarray(real, dtype="float64") - np.asarray(pronostico, dtype="float64")
    return np.mean(np.maximum(cuantil * d, (cuantil - 1) * d))


def pinball_escenarios(real, p90, p50, p10):
    """Promedio de la pinball loss de los tres escenarios (cuantiles 0.10, 0.50 y 0.90)."""
    return (pinball(real, p90, 0.10) + pinball(real, p50, 0.50) + pinball(real, p10, 0.90)) / 3


def resumen(real, pronostico, campo=None, p90=None, p10=None):
    """Diccionario con las métricas del proyecto para un pronóstico."""
    out = {
        "filas": len(real),
        "WAPE %": wape(real, pronostico) * 100,
        "MAE (bbl)": mean_absolute_error(real, pronostico),
        "R²": r2_score(real, pronostico),
        "sesgo total %": sesgo(real, pronostico) * 100,
    }
    if campo is not None:
        _, pct_campos, pct_aceite = sesgo_por_campo(real, pronostico, campo)
        out["campos dentro de ±10% %"] = pct_campos
        out["aceite en campos dentro de ±10% %"] = pct_aceite
    if p90 is not None and p10 is not None:
        out["cobertura P90-P10 %"] = cobertura(real, p90, p10) * 100
        out["pinball (bbl)"] = pinball_escenarios(real, p90, pronostico, p10)
    return out
