"""Variables del dataset pozo-fecha de corte (AGENTS.md, sección 4).

Una fila por pozo y fecha de corte:
- Predictores: solo con la producción ANTERIOR al corte.
- Respuesta: `np_12m_futura`, el aceite de los 12 meses siguientes al corte (bbl).

Reglas que aplican todas las funciones:
- **Mes ausente = cero.** Si un pozo no tiene fila en un mes posterior a su primer
  mes de producción, ese mes cuenta como producción cero. No hace falta completar la
  serie antes de llamar a estas funciones.
- Los meses anteriores al primer mes del pozo no existen: los promedios dividen entre
  los meses que el pozo lleva produciendo dentro de la ventana (un pozo con 9 meses de
  historia promedia 9 meses en `qo_prom_12m`, no 12).
- Las definiciones reproducen las fórmulas de `Entregas/Ejemplo_Dataset_PIDA_1.xlsx`.
  Dos cambios posteriores, decididos el 29/11/2026: `qo_inicial` es el mayor gasto de los
  primeros 3 meses con aceite, y `declinacion_12m` se reemplaza por `tendencia_12m`.
"""
import numpy as np
import pandas as pd

REZAGOS = [2, 3, 6, 12]   # meses antes del corte; el rezago 1 es qo_ultimo
PREDICTORES = ["edad_pozo", "qo_inicial", "qo_ultimo", "qo_prom_3m", "qo_prom_12m", "tendencia_12m",
               "np_acumulada", "rga", "corte_agua", "meses_cerrado_12m"] + [f"qo_lag_{k}" for k in REZAGOS]
# Se calculan pero no entran al modelo: sirven para comparar y para la prueba contra el Excel de ejemplo
AUXILIARES = ["qo_prom_m15_m13", "declinacion_12m"]
RESPUESTA = "np_12m_futura"


def meses_entre(fecha, corte):
    """Meses completos de `fecha` a `corte` (1 = el mes anterior al corte; 0 o negativo = futuro)."""
    corte = pd.Timestamp(corte)
    return (corte.year - fecha.dt.year) * 12 + (corte.month - fecha.dt.month)


def calcular_predictores(prod, corte, col_id="Identificador", col_fecha="fecha", col_qo="qo_bpd",
                         col_qg="qg_mmpcd", col_qw="qw_bpd", meses_qo_inicial=3):
    """Predictores de producción de cada pozo en una fecha de corte.

    prod: tabla larga, una fila por pozo y mes, con gastos diarios promedio del mes:
        aceite y agua en bpd, gas en MMpcd. Puede traer meses faltantes (valen cero).
    corte: primer día del mes de corte. **Solo se usan filas con fecha < corte.**
    meses_qo_inicial: `qo_inicial` es el mayor gasto de los primeros n meses con aceite.
        Por omisión 3: el primer mes suele ser incompleto y subestima el gasto.

    Regresa una tabla con el pozo como índice y las columnas de `PREDICTORES` y
    `AUXILIARES`, más `primer_mes` y `ultima_fecha_usada` (para verificar que no hay
    fuga de información).
    Trae todos los pozos con al menos un mes antes del corte; los filtros del proyecto
    se aplican con `aplicar_filtros`.
    """
    corte = pd.Timestamp(corte)
    # Anti-fuga: de aquí en adelante solo existe lo anterior al corte
    d = prod.loc[prod[col_fecha] < corte, [col_id, col_fecha, col_qo, col_qg, col_qw]].copy()
    d[[col_qo, col_qg, col_qw]] = d[[col_qo, col_qg, col_qw]].astype("float64")
    d["m"] = meses_entre(d[col_fecha], corte)          # 1 = mes anterior al corte
    dias = d[col_fecha].dt.days_in_month
    d["vol_aceite"] = d[col_qo] * dias                 # bbl
    d["vol_gas"] = d[col_qg] * dias                    # MMpc
    d["vol_agua"] = d[col_qw] * dias                   # bbl

    u3, u12, ref = d["m"] <= 3, d["m"] <= 12, d["m"].between(13, 15)
    d["qo_m1"] = d[col_qo].where(d["m"] == 1, 0.0)
    d["qo_u3"] = d[col_qo].where(u3, 0.0)
    d["qo_u12"] = d[col_qo].where(u12, 0.0)
    d["qo_ref"] = d[col_qo].where(ref, 0.0)
    d["aceite_u3"] = d["vol_aceite"].where(u3, 0.0)
    d["gas_u3"] = d["vol_gas"].where(u3, 0.0)
    d["agua_u3"] = d["vol_agua"].where(u3, 0.0)
    d["con_aceite_u12"] = ((d[col_qo] > 0) & u12).astype("int64")
    for k in REZAGOS:
        d[f"qo_l{k}"] = d[col_qo].where(d["m"] == k, 0.0)

    g = d.groupby(col_id)
    s = g[["qo_m1", "qo_u3", "qo_u12", "qo_ref", "aceite_u3", "gas_u3", "agua_u3", "con_aceite_u12", "vol_aceite"] + [f"qo_l{k}" for k in REZAGOS]].sum()
    out = pd.DataFrame(index=s.index)
    out["primer_mes"] = g[col_fecha].min()
    out["ultima_fecha_usada"] = g[col_fecha].max()
    out["edad_pozo"] = g["m"].max()                    # meses desde el primer mes hasta el corte

    # Meses que el pozo lleva produciendo dentro de cada ventana
    n3, n12 = out["edad_pozo"].clip(upper=3), out["edad_pozo"].clip(upper=12)
    n_ref = (out["edad_pozo"] - 12).clip(lower=0, upper=3)

    out["qo_ultimo"] = s["qo_m1"]
    out["qo_prom_3m"] = s["qo_u3"] / n3
    out["qo_prom_12m"] = s["qo_u12"] / n12
    # Promedio de los meses -15 a -13. Vacío si el pozo tiene menos de 15 meses de historial.
    prom_ref = (s["qo_ref"] / n_ref.where(n_ref > 0)).where(out["edad_pozo"] >= 15)
    out["qo_prom_m15_m13"] = prom_ref
    # Tendencia: ln((promedio de los últimos 3 meses + 1) / (promedio de los meses -15 a -13 + 1)).
    # Negativa = declina; positiva = sube. El +1 la deja definida aunque el pozo viniera de un cierre:
    # solo queda vacía por falta de historial.
    out["tendencia_12m"] = np.log((out["qo_prom_3m"] + 1) / (prom_ref + 1))
    # Definición anterior (diccionario original): 1 - prom_3m / prom_ref. Vacía si prom_ref es cero.
    out["declinacion_12m"] = 1 - out["qo_prom_3m"] / prom_ref.where(prom_ref > 0)
    out["np_acumulada"] = s["vol_aceite"]
    # Último trimestre: RGA en pc/bl y corte de agua como fracción. Vacíos si no hubo aceite (o líquidos).
    out["rga"] = s["gas_u3"] * 1e6 / s["aceite_u3"].where(s["aceite_u3"] > 0)
    liquidos = s["agua_u3"] + s["aceite_u3"]
    out["corte_agua"] = s["agua_u3"] / liquidos.where(liquidos > 0)
    out["meses_cerrado_12m"] = n12 - s["con_aceite_u12"]
    # Rezagos: gasto del mes -k antes del corte (0 si el pozo estaba cerrado; vacío si el pozo aún no existía)
    for k in REZAGOS:
        out[f"qo_lag_{k}"] = s[f"qo_l{k}"].where(out["edad_pozo"] >= k)

    # Gasto inicial: el mayor de los primeros n meses con aceite
    con_aceite = d[d[col_qo] > 0].sort_values([col_id, "m"], ascending=[True, False])
    out["qo_inicial"] = con_aceite.groupby(col_id).head(meses_qo_inicial).groupby(col_id)[col_qo].max()

    return out[["primer_mes", "ultima_fecha_usada"] + PREDICTORES + AUXILIARES]


def calcular_respuesta(prod, corte, horizonte=12, col_id="Identificador", col_fecha="fecha", col_qo="qo_bpd"):
    """`np_12m_futura`: aceite (bbl) de los `horizonte` meses desde el corte, por pozo.

    Solo trae los pozos con alguna fila en la ventana; a los demás les corresponde cero
    (mes ausente = cero), y eso lo resuelve `construir_corte`.
    """
    corte = pd.Timestamp(corte)
    fin = corte + pd.DateOffset(months=horizonte)
    d = prod.loc[(prod[col_fecha] >= corte) & (prod[col_fecha] < fin), [col_id, col_fecha, col_qo]]
    vol = d[col_qo].astype("float64") * d[col_fecha].dt.days_in_month
    return vol.groupby(d[col_id]).sum().rename(RESPUESTA)


def aplicar_filtros(df, min_meses=6):
    """Filtros del proyecto: pozo activo al corte (`qo_ultimo > 0`) y al menos 6 meses de historial."""
    return df[(df["qo_ultimo"] > 0) & (df["edad_pozo"] >= min_meses)]


def construir_corte(prod, corte, ultimo_mes_con_datos, horizonte=12, min_meses=6, **columnas):
    """Filas del dataset para una fecha de corte: predictores, respuesta y filtros.

    ultimo_mes_con_datos: último mes que cubre la fuente de producción. La respuesta solo
        se calcula si los `horizonte` meses siguientes al corte caben completos en los
        datos; si no (corte de pronóstico), queda vacía.
    columnas: nombres de columnas, si no son los de omisión (`col_id`, `col_fecha`, `col_qo`,
        `col_qg`, `col_qw`) y `meses_qo_inicial`.
    """
    corte = pd.Timestamp(corte)
    col_resp = {k: v for k, v in columnas.items() if k in ("col_id", "col_fecha", "col_qo")}
    df = aplicar_filtros(calcular_predictores(prod, corte, **columnas), min_meses).copy()
    fin_respuesta = corte + pd.DateOffset(months=horizonte - 1)
    if fin_respuesta <= pd.Timestamp(ultimo_mes_con_datos):
        respuesta = calcular_respuesta(prod, corte, horizonte, **col_resp)
        df[RESPUESTA] = respuesta.reindex(df.index).fillna(0.0)   # sin filas en la ventana = produjo cero
    else:
        df[RESPUESTA] = np.nan
    df.insert(0, "fecha_corte", corte)
    return df


def construir_dataset(prod, cortes, ultimo_mes_con_datos, **kwargs):
    """Une las filas de varios cortes. Regresa una fila por pozo y fecha de corte."""
    partes = [construir_corte(prod, c, ultimo_mes_con_datos, **kwargs).reset_index() for c in cortes]
    return pd.concat(partes, ignore_index=True)


def verificar_sin_fuga(prod, corte, col_fecha="fecha", semilla=0, **columnas):
    """Comprueba que ningún predictor usa datos con fecha >= corte.

    Calcula los predictores dos veces: con la tabla original y con una copia en la que
    todo lo que ocurre desde el corte se altera (se multiplica por un factor al azar).
    Si algún predictor cambia, está usando información del futuro.

    Regresa un diccionario con el resultado de cada comprobación; lanza AssertionError
    si alguna falla.
    """
    corte = pd.Timestamp(corte)
    original = calcular_predictores(prod, corte, col_fecha=col_fecha, **columnas)

    alterada = prod.copy()
    futuro = alterada[col_fecha] >= corte
    rng = np.random.default_rng(semilla)
    for c in (columnas.get("col_qo", "qo_bpd"), columnas.get("col_qg", "qg_mmpcd"), columnas.get("col_qw", "qw_bpd")):
        alterada[c] = alterada[c].astype("float64")
        alterada.loc[futuro, c] = alterada.loc[futuro, c] * rng.uniform(2, 10) + 1000
    con_futuro_alterado = calcular_predictores(alterada, corte, col_fecha=col_fecha, **columnas)

    resultado = {
        "filas_futuras_alteradas": int(futuro.sum()),
        "predictores_identicos": bool(original.equals(con_futuro_alterado)),
        "ultima_fecha_usada": original["ultima_fecha_usada"].max(),
        "ultima_fecha_anterior_al_corte": bool(original["ultima_fecha_usada"].max() < corte),
    }
    assert resultado["predictores_identicos"], "Algún predictor cambia al alterar los datos posteriores al corte"
    assert resultado["ultima_fecha_anterior_al_corte"], "Se usó una fecha igual o posterior al corte"
    return resultado
