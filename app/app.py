"""Tablero del PIDA: pronóstico de producción de aceite por pozo. Lee solo data/app/, que ya viene seudonimizado."""
#se corre con: .venv\Scripts\python -m streamlit run app\app.py
#los archivos los genera app/preparar_datos.py. Los pronósticos de las vistas 1, 2, 3 y 5 ya vienen calculados;
#solo el pozo tipo se calcula en vivo
from pathlib import Path
import json
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ))
from src import caracteristicas as car
from src import metricas
from src import pozo_tipo as pt

APP = RAIZ / "data" / "app"

#colores por función (paleta validada para daltonismo; el orden no se cambia)
AZUL, NARANJA, AQUA, ROJO = "#257de0", "#f47230", "#00b894", "#ec4647"
AZUL_CLARO, GRIS, TINTA = "#b6d5f8", "#9c9c9c", "#191919"
SERIES = {"Modelo": AZUL, "Arps": NARANJA, "Real": AQUA}

st.set_page_config(page_title="Pronóstico de aceite por pozo", layout="wide")
alt.data_transformers.disable_max_rows()


# ---- DATOS ----
@st.cache_data
def cargar():
    pron = pd.read_parquet(APP / "pronosticos.parquet")
    pron["corte"] = pron["fecha_corte"].dt.strftime("%Y-%m")
    pron["tamaño"] = pd.cut(pron["qo_prom_12m"], [-1, 10, 100, 1000, 1e9], labels=["Menos de 10 bpd", "10 a 100 bpd", "100 a 1,000 bpd", "Más de 1,000 bpd"]).astype(str)
    return {
        "pron": pron,
        "hist": pd.read_parquet(APP / "historia.parquet"),
        "expl": pd.read_parquet(APP / "explicacion.parquet"),
        "tipo": pd.read_parquet(APP / "pozo_tipo.parquet"),
        "perfil_formacion": pd.read_parquet(APP / "perfil_formacion.parquet"),
        "perfil_zona": pd.read_parquet(APP / "perfil_zona.parquet"),
        "analogos_cuenca": pd.read_parquet(APP / "analogos_cuenca.parquet"),
        "comp1": pd.read_csv(APP / "tabla_comparativa_escenario1.csv", index_col=0),
        "comp2": pd.read_csv(APP / "tabla_comparativa_escenario2.csv", index_col=0),
        "importancia": pd.read_csv(APP / "importancia_escenario1.csv"),
        "meta": json.load(open(APP / "meta.json", encoding="utf-8")),
    }


@st.cache_resource
def cargar_modelo_pozo_tipo():
    return joblib.load(APP / "modelo_pozo_tipo.joblib")


def miles(x, sufijo=" bbl"):
    """Regresa el número con separador de miles; en millones si es grande."""
    if x is None or pd.isna(x):
        return "sin dato"
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.2f} MM{sufijo.strip()}" if sufijo.strip() else f"{x / 1e6:,.2f} MM"
    return f"{x:,.0f}{sufijo}"


def sin_ejes(grafica, alto=420):
    return grafica.properties(height=alto).configure_view(stroke=None).configure_axis(grid=False, domain=False, ticks=False, labels=False, title=None)


def con_estilo(grafica, alto=320):
    return grafica.properties(height=alto).configure_view(stroke=None).configure_axis(gridColor="#ececec", domainColor="#cfcfcf", tickColor="#cfcfcf", labelColor="#666666", titleColor="#666666")


VENTANAS = {"3 años": 36, "5 años": 60, "Todo": None}
TONOS = ["#00695c", "#00917a", "#00b894", "#5fd4bb", "#a8e8da"]  # del productor mayor al menor; «Otros» va en gris
PUNTOS = {"Modelo (P50)": AZUL, "Arps": NARANJA, "Real": TINTA}


def elegir_ventana(clave):
    """Cuánta historia se ve antes del corte: con menos años, el año pronosticado ocupa más espacio."""
    return VENTANAS[st.radio("Historia", list(VENTANAS), index=0, horizontal=True, key=clave)]


def area_apilada(g, por, fecha, meses_atras):
    """Producción mensual apilada por grupo (pozo o campo) y, en el año pronosticado, el promedio del modelo, de Arps y el real."""
    h = D["hist"].merge(g[["id_pozo", por]], on="id_pozo")
    fin = fecha + pd.DateOffset(months=11)
    inicio = h["fecha"].min() if meses_atras is None else fecha - pd.DateOffset(months=meses_atras)
    h = h[(h["fecha"] >= inicio) & (h["fecha"] <= fin)]
    #los cinco que más produjeron en la ventana se ven por separado; el resto se junta
    orden = h.groupby(por)["qo_bpd"].sum().sort_values(ascending=False)
    primeros = orden.index[:len(TONOS)].tolist()
    h = h.assign(grupo=h[por].where(h[por].isin(primeros), "Otros"))
    grupos = primeros + (["Otros"] if len(orden) > len(TONOS) else [])
    meses = pd.date_range(inicio, min(fin, h["fecha"].max()), freq="MS")
    apilado = h.groupby(["grupo", "fecha"])["qo_bpd"].sum().unstack("grupo").reindex(index=meses, columns=grupos).fillna(0.0)
    apilado = apilado.rename_axis("fecha").reset_index().melt("fecha", var_name="grupo", value_name="bpd")
    apilado["orden"] = apilado["grupo"].map({n: i for i, n in enumerate(grupos)})
    areas = alt.Chart(apilado).mark_area(stroke="white", strokeWidth=0.6).encode(
        x=alt.X("fecha:T", title=None), y=alt.Y("bpd:Q", stack="zero", title="Aceite (bpd)"),
        color=alt.Color("grupo:N", scale=alt.Scale(domain=grupos, range=TONOS[:len(primeros)] + ["#c9c9c9"]), legend=alt.Legend(title=None, orient="top")),
        order=alt.Order("orden:Q"), tooltip=["grupo", alt.Tooltip("fecha:T", format="%b %Y"), alt.Tooltip("bpd:Q", title="bpd", format=",.0f")])

    #el pronóstico es un volumen de 12 meses: lo dibujamos como gasto promedio de ese año, igual que el real
    dias = float(pd.date_range(fecha, periods=12, freq="MS").days_in_month.to_numpy().sum())
    valores = {"Modelo (P50)": g["p50"].sum() / dias, "Arps": g["arps"].sum() / dias}
    if g["real"].notnull().any():
        valores["Real"] = g["real"].sum() / dias
    marcas = pd.DataFrame({"serie": list(valores), "bpd": list(valores.values()), "desde": fecha, "hasta": fin, "medio": fecha + pd.DateOffset(months=5, days=15)})
    color = alt.Color("serie:N", scale=alt.Scale(domain=list(PUNTOS), range=list(PUNTOS.values())), legend=alt.Legend(title="Promedio del año pronosticado", orient="top"))
    info = ["serie", alt.Tooltip("bpd:Q", title="bpd promedio", format=",.0f")]
    rango = pd.DataFrame({"desde": [fecha], "hasta": [fin], "p90": [g["p90"].sum() / dias], "p10": [g["p10"].sum() / dias]})
    banda = alt.Chart(rango).mark_rect(color=AZUL, opacity=0.18).encode(x="desde:T", x2="hasta:T", y="p90:Q", y2="p10:Q", tooltip=[alt.Tooltip("p90:Q", title="P90 (bpd)", format=",.0f"), alt.Tooltip("p10:Q", title="P10 (bpd)", format=",.0f")])
    tramos = alt.Chart(marcas).mark_rule(strokeWidth=2.5).encode(x="desde:T", x2="hasta:T", y="bpd:Q", color=color, tooltip=info)
    puntos = alt.Chart(marcas).mark_point(size=130, filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(x="medio:T", y="bpd:Q", color=color, tooltip=info)
    corte_ = alt.Chart(pd.DataFrame({"fecha": [fecha]})).mark_rule(color=GRIS, strokeDash=[4, 4]).encode(x="fecha:T")
    return con_estilo(alt.layer(areas, banda, alt.layer(tramos, puntos), corte_).resolve_scale(color="independent"), 380)


if not (APP / "pronosticos.parquet").exists():
    st.error("Faltan los archivos del tablero. Genera primero los datos con:  python app/preparar_datos.py")
    st.stop()
D = cargar()
pron, META = D["pron"], D["meta"]

# ---- BARRA LATERAL ----
with st.sidebar:
    st.title("Pronóstico de aceite")
    vista = st.radio("Vista", ["Resumen", "Pozo", "Campo", "Pozo tipo", "Desempeño del modelo"])
    st.divider()
    if vista != "Pozo tipo":
        cortes = sorted(pron["corte"].unique(), reverse=True)
        etiqueta_corte = {c: (f"{c} (pronóstico)" if c == cortes[0] else f"{c} (prueba)" if c >= "2022" else f"{c} (entrenamiento)") for c in cortes}
        corte = st.selectbox("Fecha de corte", cortes, index=1, format_func=lambda c: etiqueta_corte.get(c, c), help="El pronóstico cubre los 12 meses siguientes al corte.")
        cuencas = st.multiselect("Cuenca", sorted(pron["cuenca"].unique()), placeholder="Todas")
        base = pron[pron["corte"] == corte]
        if cuencas:
            base = base[base["cuenca"].isin(cuencas)]
        tamaños = st.multiselect("Tamaño del pozo", ["Menos de 10 bpd", "10 a 100 bpd", "100 a 1,000 bpd", "Más de 1,000 bpd"], placeholder="Todos")
        if tamaños:
            base = base[base["tamaño"].isin(tamaños)]
    st.caption(f"Datos a {META['ultimo_mes_con_datos']}. Pozos y campos con nombre ficticio.")

tiene_real = vista != "Pozo tipo" and base["real"].notnull().any()


# ---- VISTA 1: RESUMEN ----
def vista_resumen():
    st.header("Resumen")
    st.caption(f"Corte {etiqueta_corte[corte]}. Modelo: {META['modelo_escenario1']}.")
    if base.empty:
        st.info("No hay pozos con esos filtros.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pozos", f"{len(base):,}")
    c2.metric("Aceite pronosticado (P50)", miles(base["p50"].sum()))
    if tiene_real:
        c3.metric("WAPE del modelo", f"{metricas.wape(base['real'], base['p50']):.1%}", help="Error absoluto ponderado: entre menor, mejor.")
        w_arps = metricas.wape(base["real"], base["arps"])
        c4.metric("WAPE de Arps", f"{w_arps:.1%}", delta=f"{(metricas.wape(base['real'], base['p50']) / w_arps - 1):.1%} el modelo", delta_color="inverse")
    else:
        c3.metric("Conservador (P90)", miles(base["p90"].sum()))
        c4.metric("Optimista (P10)", miles(base["p10"].sum()))

    st.subheader("Producción y pronóstico")
    st.altair_chart(area_apilada(base, "campo", base["fecha_corte"].iloc[0], elegir_ventana("ventana_resumen")), width="stretch")
    st.caption("Áreas: producción mensual de los pozos con pronóstico en este corte, apilada por campo. A la derecha de la línea punteada, el año pronosticado: cada punto es el gasto promedio de esos 12 meses y la banda azul, el rango P90-P10 (suma de los escenarios de los pozos).")

    izq, der = st.columns([3, 2])
    with izq:
        opciones =["Pronóstico P50"] + (["Error del modelo"] if tiene_real else [])
        color_por = st.radio("Colorear por", opciones, horizontal=True)
        m = base.dropna(subset=["x_km", "y_km"]).copy()
        m["Pronóstico P50 (bbl)"] = m["p50"].round(0)
        if color_por == "Error del modelo":
            m["Error"] = np.log10((m["p50"] + 1) / (m["real"] + 1)).clip(-1, 1)
            m["Pronóstico entre real"] = ((m["p50"] + 1) / (m["real"] + 1)).round(2)
            color = alt.Color("Error:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[AZUL, "#efefef", ROJO]),
                              legend=alt.Legend(title="Pronóstico / real", values=[-1, 0, 1], labelExpr="datum.value == -1 ? '10 veces menos' : datum.value == 0 ? 'igual' : '10 veces más'"))
            tooltip = ["pozo", "campo", alt.Tooltip("Pronóstico P50 (bbl):Q", format=","), "Pronóstico entre real"]
        else:
            color = alt.Color("Pronóstico P50 (bbl):Q", scale=alt.Scale(type="log", range=["#cce3fd", "#0e3d7e"]), legend=alt.Legend(title="P50 (bbl)", format="~s"))
            tooltip = ["pozo", "campo", alt.Tooltip("Pronóstico P50 (bbl):Q", format=",")]
        mapa = alt.Chart(m.sort_values("p50")).mark_circle(size=28, opacity=0.85, stroke="white", strokeWidth=0.4).encode(
            x=alt.X("x_km:Q", scale=alt.Scale(zero=False)), y=alt.Y("y_km:Q", scale=alt.Scale(zero=False)), color=color, tooltip=tooltip).interactive()
        st.altair_chart(sin_ejes(mapa, 440), width="stretch")
        st.caption("Posición relativa de los pozos. Sin mapa base ni coordenadas.")
    with der:
        st.subheader("Por campo")
        por_campo = base.groupby("campo").agg(Pozos=("pozo", "size"), P90=("p90", "sum"), P50=("p50", "sum"), P10=("p10", "sum"), Real=("real", lambda s: s.sum() if s.notnull().any() else np.nan)).sort_values("P50", ascending=False)
        if not tiene_real:
            por_campo = por_campo.drop(columns="Real")
        st.dataframe(por_campo.round(0), height=400, column_config={c: st.column_config.NumberColumn(format="localized") for c in ["P90", "P50", "P10", "Real"]})
        st.caption("P90 y P10 por campo son la suma de los escenarios de sus pozos: un rango más amplio que el real del campo.")


# ---- VISTA 2: POZO ----
def vista_pozo():
    st.header("Pozo")
    if base.empty:
        st.info("No hay pozos con esos filtros.")
        return
    a, b = st.columns(2)
    campo = a.selectbox("Campo", sorted(base["campo"].unique()))
    pozos = base[base["campo"] == campo].sort_values("p50", ascending=False)
    pozo = b.selectbox("Pozo", pozos["pozo"].tolist(), help="Ordenados de mayor a menor pronóstico.")
    f = pozos[pozos["pozo"] == pozo].iloc[0]
    fecha = f["fecha_corte"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Conservador (P90)", miles(f["p90"]))
    c2.metric("Medio (P50)", miles(f["p50"]))
    c3.metric("Optimista (P10)", miles(f["p10"]))
    if pd.notnull(f["real"]):
        c4.metric("Real", miles(f["real"]), delta=f"{(f['p50'] / f['real'] - 1):+.0%} el P50" if f["real"] > 0 else None, delta_color="off")
    else:
        c4.metric("Arps", miles(f["arps"]))

    #historia, curva de Arps y pronóstico, todo en bpd (un solo eje)
    h = D["hist"][D["hist"]["id_pozo"] == f["id_pozo"]]
    atras = elegir_ventana("ventana_pozo")
    meses = pd.date_range(h["fecha"].min() if atras is None else fecha - pd.DateOffset(months=atras), fecha + pd.DateOffset(months=11), freq="MS")
    serie = h.set_index("fecha")["qo_bpd"].reindex(meses)
    serie[(serie.index < fecha) | pd.notnull(f["real"])] = serie[(serie.index < fecha) | pd.notnull(f["real"])].fillna(0.0)
    real = pd.DataFrame({"fecha": meses, "bpd": serie.to_numpy(), "serie": "Real"}).dropna()
    dias = float(pd.date_range(fecha, periods=12, freq="MS").days_in_month.to_numpy().sum())
    futuro = pd.date_range(fecha, periods=12, freq="MS")
    banda = pd.DataFrame({"fecha": futuro, "p90": f["p90"] / dias, "p10": f["p10"] / dias, "bpd": f["p50"] / dias, "serie": "Modelo"})
    capas = []
    if pd.notnull(f["qi"]):
        n = int(min(12, f["edad_pozo"]))
        t = np.arange(n + 12)
        q = f["qi"] * np.exp(-f["di"] * t) if f["b"] < 1e-6 else f["qi"] / np.power(1 + f["b"] * f["di"] * t, 1 / f["b"])
        arps = pd.DataFrame({"fecha": pd.date_range(fecha - pd.DateOffset(months=n), periods=n + 12, freq="MS"), "bpd": q, "serie": "Arps"})
    else:
        arps = pd.DataFrame({"fecha": futuro, "bpd": f["arps"] / dias, "serie": "Arps"})
    escala = alt.Scale(domain=list(SERIES), range=list(SERIES.values()))
    eje_x = alt.X("fecha:T", title=None)
    capas.append(alt.Chart(banda).mark_area(opacity=0.25, color=AZUL).encode(x=eje_x, y=alt.Y("p90:Q", title="Aceite (bpd)"), y2="p10:Q",
                                                                          tooltip=[alt.Tooltip("p90:Q", title="P90 (bpd)", format=",.0f"), alt.Tooltip("p10:Q", title="P10 (bpd)", format=",.0f")]))
    lineas = pd.concat([real, arps, banda[["fecha", "bpd", "serie"]]])
    capas.append(alt.Chart(lineas).mark_line(strokeWidth=2).encode(x=eje_x, y="bpd:Q", color=alt.Color("serie:N", scale=escala, legend=alt.Legend(title=None, orient="top")),
                                                                 tooltip=["serie", alt.Tooltip("fecha:T", format="%b %Y"), alt.Tooltip("bpd:Q", title="bpd", format=",.0f")]))
    capas.append(alt.Chart(pd.DataFrame({"fecha": [fecha]})).mark_rule(color=GRIS, strokeDash=[4, 4]).encode(x="fecha:T"))
    #puntos a media ventana: el promedio del año según el modelo y el que de verdad se dio
    medio = fecha + pd.DateOffset(months=5, days=15)
    marcas = [{"fecha": medio, "bpd": f["p50"] / dias, "serie": "Modelo"}] + ([{"fecha": medio, "bpd": f["real"] / dias, "serie": "Real"}] if pd.notnull(f["real"]) else [])
    capas.append(alt.Chart(pd.DataFrame(marcas)).mark_point(size=130, filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(
        x="fecha:T", y="bpd:Q", color=alt.Color("serie:N", scale=escala, legend=None), tooltip=["serie", alt.Tooltip("bpd:Q", title="bpd promedio del año", format=",.0f")]))
    st.altair_chart(con_estilo(alt.layer(*capas), 340), width="stretch")
    st.caption("Línea punteada: fecha de corte. La banda azul es el rango P90-P10 del modelo, como gasto promedio de los 12 meses. Los puntos comparan ese promedio: el del modelo (azul) contra el real (verde).")

    e = D["expl"][(D["expl"]["id_pozo"] == f["id_pozo"]) & (D["expl"]["fecha_corte"] == fecha)]
    if not e.empty:
        st.subheader("Qué movió este pronóstico")
        e = e.assign(sentido=np.where(e["efecto"] >= 0, "Sube el pronóstico", "Baja el pronóstico"), cambio=(np.expm1(e["efecto"]) * 100).round(1))
        barras = alt.Chart(e).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("cambio:Q", title="Cambio aproximado en el pronóstico (%)"), y=alt.Y("variable:N", sort=alt.EncodingSortField("efecto", op="sum", order="descending"), title=None),
            color=alt.Color("sentido:N", scale=alt.Scale(domain=["Sube el pronóstico", "Baja el pronóstico"], range=[AZUL, ROJO]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["variable", alt.Tooltip("cambio:Q", title="Cambio (%)")])
        st.altair_chart(con_estilo(barras, 230), width="stretch")
        st.caption("Las seis variables con más efecto, respecto a suponer que el pozo sigue igual que su último mes.")


# ---- VISTA 3: CAMPO ----
def vista_campo():
    st.header("Campo")
    if base.empty:
        st.info("No hay pozos con esos filtros.")
        return
    orden = base.groupby("campo")["p50"].sum().sort_values(ascending=False).index.tolist()
    campo = st.selectbox("Campo", orden, help="Ordenados de mayor a menor pronóstico.")
    g = base[base["campo"] == campo]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pozos", f"{len(g):,}")
    c2.metric("Pronóstico (P50)", miles(g["p50"].sum()))
    if tiene_real:
        real = g["real"].sum()
        c3.metric("Real", miles(real))
        c4.metric("Sesgo del campo", f"{g['p50'].sum() / real - 1:+.1%}" if real > 0 else "sin dato", help="Suma de pronósticos entre suma real, menos 1. El criterio es ±10%.")
    else:
        c3.metric("Conservador (P90)", miles(g["p90"].sum()))
        c4.metric("Optimista (P10)", miles(g["p10"].sum()))

    st.altair_chart(area_apilada(g, "pozo", g["fecha_corte"].iloc[0], elegir_ventana("ventana_campo")), width="stretch")
    st.caption("Áreas: producción mensual de los pozos del campo con pronóstico en este corte, apilada por pozo. A la derecha de la línea punteada, el año pronosticado: cada punto es el gasto promedio de esos 12 meses y la banda azul, el rango P90-P10.")

    #el campo en todos los cortes: real contra modelo y Arps
    st.subheader("En todos los cortes")
    todo = pron[pron["campo"] == campo]
    filas = []
    for c, t in todo.groupby("corte"):
        filas += [{"corte": c, "serie": "Modelo", "bbl": t["p50"].sum()}, {"corte": c, "serie": "Arps", "bbl": t["arps"].sum()}]
        if t["real"].notnull().any():
            filas.append({"corte": c, "serie": "Real", "bbl": t["real"].sum()})
    barras = alt.Chart(pd.DataFrame(filas)).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("corte:N", title="Fecha de corte"), xOffset=alt.XOffset("serie:N", sort=list(SERIES)), y=alt.Y("bbl:Q", title="Aceite de los 12 meses siguientes (bbl)", axis=alt.Axis(format="~s")),
        color=alt.Color("serie:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())), legend=alt.Legend(title=None, orient="top")),
        tooltip=["corte", "serie", alt.Tooltip("bbl:Q", title="bbl", format=",.0f")])
    st.altair_chart(con_estilo(barras, 300), width="stretch")

    st.subheader("Pozos del campo")
    tabla = g[["pozo", "p90", "p50", "p10", "arps"] + (["real"] if tiene_real else [])].sort_values("p50", ascending=False).rename(columns={"pozo": "Pozo", "p90": "P90", "p50": "P50", "p10": "P10", "arps": "Arps", "real": "Real"})
    st.dataframe(tabla.set_index("Pozo").round(0), height=320, column_config={c: st.column_config.NumberColumn(format="localized") for c in ["P90", "P50", "P10", "Arps", "Real"]})


# ---- VISTA 4: POZO TIPO ----
def vista_pozo_tipo():
    st.header("Pozo tipo")
    st.caption(f"Producción de los meses 4 a 15 de un pozo nuevo. Modelo: {META['modelo_escenario2']}, entrenado con {META['pozos_entrenamiento_pozo_tipo']:,} pozos.")
    zonas, formaciones = D["perfil_zona"], D["perfil_formacion"]
    a, b, c = st.columns(3)
    cuenca = a.selectbox("Cuenca", sorted(zonas["cuenca"].unique()))
    z = zonas[zonas["cuenca"] == cuenca]
    provincia = b.selectbox("Provincia geológica", sorted(z["provincia_geologica"].unique()))
    z = z[z["provincia_geologica"] == provincia]
    ubicacion = c.selectbox("Ubicación", sorted(z["ubicacion"].unique()))
    zona = z[z["ubicacion"] == ubicacion].iloc[0]
    a, b, c = st.columns(3)
    opciones = ["No la conozco"] + sorted(formaciones.loc[formaciones["cuenca"] == cuenca, "formacion_productora"])
    formacion = a.selectbox("Formación productora", opciones, index=1 if len(opciones) > 1 else 0)
    trayectoria = b.selectbox("Trayectoria", ["Direccional", "Horizontal", "Vertical", "No la conozco"])
    profundidad = c.number_input("Profundidad total (m)", 200, 9000, int(zona["prof_total_m"]) if pd.notnull(zona["prof_total_m"]) else 3000, step=100)
    a, b, c = st.columns(3)
    qo = a.number_input("Gasto inicial (bpd)", 1, 30000, int(max(1, zona["qo_inicial_mediana"])), help="El mayor gasto de los primeros 3 meses, o el de la prueba de terminación.")
    con_reservas = b.checkbox("El campo tiene reservas 1P", value=pd.notnull(zona["log_reservas_1p_recuperables"]))
    recuperable = c.number_input("Reserva 1P recuperable del campo (MMb)", 0.0, 20000.0, float(round(np.expm1(zona["log_reservas_1p_recuperables"]), 1)) if pd.notnull(zona["log_reservas_1p_recuperables"]) else 50.0, disabled=not con_reservas)

    perfil = formaciones[(formaciones["cuenca"] == cuenca) & (formaciones["formacion_productora"] == formacion)]
    fila = {"cuenca": cuenca, "ubicacion": ubicacion, "provincia_geologica": provincia, "trayectoria_grupo": None if trayectoria == "No la conozco" else trayectoria,
            "formacion_productora": None if perfil.empty else formacion, "periodo": None if perfil.empty else perfil["periodo"].iat[0], "litologia_grupo": None if perfil.empty else perfil["litologia_grupo"].iat[0],
            "log_qo_inicial": np.log1p(qo), "prof_total_m": float(profundidad), "prof_vertical_m": zona["prof_vertical_m"], "latitud": zona["latitud"], "longitud": zona["longitud"],
            "log_reservas_1p_recuperables": np.log1p(recuperable) if con_reservas else np.nan, "log_reservas_1p_remanentes": zona["log_reservas_1p_remanentes"] if con_reservas else np.nan,
            "fraccion_recuperada": zona["fraccion_recuperada"] if con_reservas else np.nan, "sin_reserva": not con_reservas, "sin_yacimiento": perfil.empty, "coord_aproximada": True}
    for v in ["edad_ma"] + pt.GEOLOGICAS:
        fila[v] = np.nan if perfil.empty else perfil[v].iat[0]
    X = pd.DataFrame([fila])
    X[pt.NUMERICAS["arboles"]] = X[pt.NUMERICAS["arboles"]].astype("float64")
    X = car.preparar_X(X, pt.NUMERICAS["arboles"], pt.CATEGORICAS, pt.INDICADORES)
    p90, p50, p10 = np.sort(car.a_barriles(cargar_modelo_pozo_tipo().predict(X, quantiles=[0.10, 0.50, 0.90]))[0])

    ref = perfil if not perfil.empty else D["analogos_cuenca"][D["analogos_cuenca"]["cuenca"] == cuenca]
    origen = f"{int(ref['pozos'].iat[0])} pozos de la misma formación y cuenca" if not perfil.empty else f"{int(ref['pozos'].iat[0])} pozos de la cuenca"
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Conservador (P90)", miles(p90))
    c2.metric("Medio (P50)", miles(p50))
    c3.metric("Optimista (P10)", miles(p10))
    c4.metric("Pozo tipo convencional", miles(ref["analogos_promedio"].iat[0]), help=f"Promedio de {origen}.")

    rangos = pd.DataFrame([{"método": "Modelo", "p90": p90, "p50": p50, "p10": p10},
                           {"método": "Análogos", "p90": ref["analogos_p90"].iat[0], "p50": ref["analogos_p50"].iat[0], "p10": ref["analogos_p10"].iat[0]}])
    escala = alt.Scale(domain=["Modelo", "Análogos"], range=[AZUL, NARANJA])
    eje = alt.X("p90:Q", title="Aceite de los meses 4 a 15 (bbl)", axis=alt.Axis(format="~s"))
    info = ["método", alt.Tooltip("p90:Q", title="P90", format=",.0f"), alt.Tooltip("p50:Q", title="P50", format=",.0f"), alt.Tooltip("p10:Q", title="P10", format=",.0f")]
    barra = alt.Chart(rangos).mark_bar(height=14, cornerRadius=4, opacity=0.45).encode(x=eje, x2="p10:Q", y=alt.Y("método:N", title=None, sort=["Modelo", "Análogos"]), color=alt.Color("método:N", scale=escala, legend=None), tooltip=info)
    punto = alt.Chart(rangos).mark_tick(thickness=3, size=26).encode(x="p50:Q", y=alt.Y("método:N", sort=["Modelo", "Análogos"]), color=alt.Color("método:N", scale=escala, legend=None), tooltip=info)
    st.altair_chart(con_estilo(barra + punto, 140), width="stretch")
    st.caption(f"Barra: rango P90 a P10. Marca: P50. Análogos: {origen}.")
    if perfil.empty and formacion != "No la conozco":
        st.info("Esa formación tiene menos de 5 pozos; se pronostica sin datos de yacimiento.")


# ---- VISTA 5: DESEMPEÑO ----
def vista_desempeño():
    st.header("Desempeño del modelo")
    prueba = pron[pron["conjunto"] == "Prueba"]
    if cuencas:
        prueba = prueba[prueba["cuenca"].isin(cuencas)]
    if tamaños:
        prueba = prueba[prueba["tamaño"].isin(tamaños)]
    st.caption("Conjunto de prueba: cortes de 2022, 2023 y 2024, que el modelo no vio al entrenar. El filtro de fecha de corte no aplica aquí.")
    if prueba.empty:
        st.info("No hay pozos de prueba con esos filtros.")
        return
    real = prueba["real"]
    w_m, w_a = metricas.wape(real, prueba["p50"]), metricas.wape(real, prueba["arps"])
    _, campos_m, _ = metricas.sesgo_por_campo(real, prueba["p50"], prueba["campo"])
    cob_m, cob_a = metricas.cobertura(real, prueba["p90"], prueba["p10"]), metricas.cobertura(real, prueba["arps_p90"], prueba["arps_p10"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("WAPE del modelo", f"{w_m:.1%}", delta=f"{w_m / w_a - 1:.1%} contra Arps", delta_color="inverse", help="Meta: al menos 15% menor que Arps.")
    c2.metric("WAPE de Arps", f"{w_a:.1%}")
    c3.metric("Cobertura P90-P10", f"{cob_m:.1%}", delta=f"Arps: {cob_a:.1%}", delta_color="off", help="Meta: entre 75% y 85% de los valores reales dentro del rango.")
    c4.metric("Campos dentro de ±10%", f"{campos_m:.1f}%", help="Criterio de sesgo por campo.")

    izq, der = st.columns(2)
    with izq:
        st.subheader("Error por segmento")
        seg = st.selectbox("Segmento", ["Año de corte", "Meses cerrado", "Historial", "Tamaño del pozo", "Cuenca"])
        p = prueba.copy()
        p["grupo"] = {"Año de corte": p["corte"].str[:4],
                      "Meses cerrado": pd.cut(p["meses_cerrado_12m"], [-1, 0, 3, 12], labels=["Sin cierres", "1 a 3 meses", "4 o más"]).astype(str),
                      "Historial": pd.cut(p["edad_pozo"], [0, 23, 60, 5000], labels=["Menos de 24 meses", "24 a 60 meses", "Más de 60 meses"]).astype(str),
                      "Tamaño del pozo": p["tamaño"], "Cuenca": p["cuenca"]}[seg]
        filas = []
        for grupo, t in p.groupby("grupo"):
            if len(t) >= 20 and t["real"].sum() > 0:
                filas += [{"grupo": grupo, "serie": "Modelo", "WAPE": metricas.wape(t["real"], t["p50"]) * 100, "pozos": len(t)}, {"grupo": grupo, "serie": "Arps", "WAPE": metricas.wape(t["real"], t["arps"]) * 100, "pozos": len(t)}]
        barras = alt.Chart(pd.DataFrame(filas)).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("grupo:N", title=None), yOffset=alt.YOffset("serie:N", sort=["Modelo", "Arps"]), x=alt.X("WAPE:Q", title="WAPE (%)"),
            color=alt.Color("serie:N", scale=alt.Scale(domain=["Modelo", "Arps"], range=[AZUL, NARANJA]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["grupo", "serie", alt.Tooltip("WAPE:Q", format=".1f"), alt.Tooltip("pozos:Q", title="Filas", format=",")])
        st.altair_chart(con_estilo(barras, 300), width="stretch")
    with der:
        st.subheader("Calibración de los escenarios")
        filas = []
        for serie, (a, m, b) in {"Modelo": ("p90", "p50", "p10"), "Arps": ("arps_p90", "arps", "arps_p10")}.items():
            for esperado, col in [(10, a), (50, m), (90, b)]:
                filas.append({"serie": serie, "Esperado (%)": esperado, "Observado (%)": (real < prueba[col]).mean() * 100})
        ideal = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(color=GRIS, strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="Probabilidad esperada (%)"), y=alt.Y("y:Q", title="Frecuencia observada (%)"))
        puntos = alt.Chart(pd.DataFrame(filas)).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
            x="Esperado (%):Q", y="Observado (%):Q", color=alt.Color("serie:N", scale=alt.Scale(domain=["Modelo", "Arps"], range=[AZUL, NARANJA]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["serie", "Esperado (%)", alt.Tooltip("Observado (%):Q", format=".1f")])
        st.altair_chart(con_estilo(ideal + puntos, 300), width="stretch")
        st.caption("Qué porcentaje de las veces el valor real quedó por debajo del P90, del P50 y del P10. Sobre la diagonal: escenarios bien calibrados.")

    izq, der = st.columns(2)
    with izq:
        st.subheader("Modelos comparados")
        comp = D["comp1"][["WAPE %", "MAE (bbl)", "sesgo total %", "cobertura P90-P10 %"]].rename(columns={"WAPE %": "WAPE (%)", "sesgo total %": "Sesgo (%)", "cobertura P90-P10 %": "Cobertura (%)"})
        st.dataframe(comp.round(1), column_config={"MAE (bbl)": st.column_config.NumberColumn(format="localized")})
        st.caption("Toda la prueba, sin filtros.")
    with der:
        st.subheader("Dónde gana Arps")
        gana_arps = (real - prueba["arps"]).abs() < (real - prueba["p50"]).abs()
        st.metric("Pozos donde Arps acierta más", f"{gana_arps.mean():.1%}")
        st.caption("El modelo no es mejor en cada pozo: en los pozos estables, una curva plana es difícil de mejorar. Su ventaja está en los pozos con poca historia o con cierres, y en dar un rango creíble.")
        imp = D["importancia"].head(8)
        barras = alt.Chart(imp).mark_bar(cornerRadiusEnd=4, color=AZUL, height=16).encode(x=alt.X("porcentaje:Q", title="Peso en los pronósticos (%)"), y=alt.Y("variable:N", sort="-x", title=None), tooltip=["variable", alt.Tooltip("porcentaje:Q", title="%")])
        st.altair_chart(con_estilo(barras, 240), width="stretch")


{"Resumen": vista_resumen, "Pozo": vista_pozo, "Campo": vista_campo, "Pozo tipo": vista_pozo_tipo, "Desempeño del modelo": vista_desempeño}[vista]()
