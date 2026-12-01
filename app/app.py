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
        "zona_formacion": pd.read_parquet(APP / "zona_formacion.parquet"),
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
    return grafica.properties(height=alto).configure_view(stroke=None).configure_axis(gridColor="#ececec", domainColor="#cfcfcf", tickColor="#cfcfcf", labelColor="#666666", titleColor="#666666", labelLimit=320)


def leer(texto):
    """Nota corta debajo de cada módulo: qué se ve, en palabras sencillas."""
    st.caption(f"**Cómo leerlo.** {texto}")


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
    vista = st.radio("Vista", ["Resumen", "Pozo", "Campo", "Pozo tipo", "Desempeño del modelo", "Glosario"])
    st.divider()
    if vista not in ("Pozo tipo", "Glosario"):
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

tiene_real = vista not in ("Pozo tipo", "Glosario") and base["real"].notnull().any()


# ---- VISTA 1: RESUMEN ----
def vista_resumen():
    st.header("Resumen")
    st.markdown("**¿Puede un modelo que aprende de miles de pozos pronosticar el aceite de los próximos 12 meses mejor que una curva de declinación de Arps ajustada pozo por pozo?** "
                "Este tablero muestra el pronóstico por pozo con sus escenarios P90, P50 y P10, y lo compara contra Arps y contra lo que realmente se produjo.")
    a, b, c = st.columns(3)
    a.markdown("**De qué va**\n\n"
               "- Pronóstico del aceite acumulado de los 12 meses siguientes a una fecha de corte, por pozo.\n"
               "- Dos casos: pozos con historial y pozo tipo para campos nuevos.\n"
               "- Datos de la CNH: producción mensual por pozo, inventario de pozos, reservas por campo y atributos de yacimiento.\n"
               "- Pozos y campos se muestran con nombre ficticio.")
    b.markdown("**Los datos**\n\n"
               "- 8,139 pozos, con cerca de 2 millones de registros mensuales de producción.\n"
               "- Por pozo: unos 12 años de historia mensual (mediana de 148 meses; desde 6 meses hasta más de 80 años).\n"
               "- Cada pozo se pronostica en varias fechas de corte (5 en promedio): 39,831 casos en total.\n"
               "- **Entrenamiento:** 23,662 casos de 7,265 pozos (cortes de 2017 a 2021).\n"
               "- **Prueba:** 12,327 casos de 5,341 pozos (cortes de 2022 a 2024), que el modelo no vio.")
    c.markdown("**Variables usadas**\n\n"
               "- *Producción del pozo:* gasto inicial, último gasto, promedios de 3 y 12 meses, rezagos, tendencia, acumulada, relación gas-aceite, corte de agua y meses cerrado.\n"
               "- *Pozo y campo:* edad del pozo, ubicación, cuenca, provincia geológica y reservas 1P del campo.\n"
               "- *Geología:* formación, edad geológica, litología, porosidad, permeabilidad, °API, profundidad, presión y temperatura.\n"
               "- *Respuesta:* aceite de los 12 meses siguientes (bbl).")
    a, b, c = st.columns(3)
    a.markdown("**Qué se hizo**\n\n"
               "1. Limpieza y cruce de las fuentes.\n"
               "2. Una fila por pozo y fecha de corte, sin usar nada posterior al corte.\n"
               "3. Línea base de Arps, el método tradicional.\n"
               "4. Entrenamiento y comparación de los modelos.\n"
               "5. Evaluación en años que el modelo no vio.\n"
               "6. Resultado: 16% menos error (WAPE) que Arps en la prueba.")
    b.markdown("**Modelos**\n\n"
               "- *Arps:* la referencia; una curva de declinación ajustada a cada pozo.\n"
               "- *Ridge:* regresión lineal regularizada; el modelo sencillo y explicable.\n"
               "- *Random Forest por cuantiles:* muchos árboles de decisión; el elegido para el pozo tipo.\n"
               "- *LightGBM:* árboles en secuencia (gradient boosting); **el elegido para pozos con historial**.\n"
               "- *XGBoost:* otra versión de gradient boosting, para comparar.\n"
               "- Los tres de árboles dan los escenarios P90, P50 y P10 con regresión por cuantiles.")
    c.markdown("**Próximos pasos**\n\n"
               "- Quitar variables una por una (o por grupos) y medir cuánto cambia el error, para dejar un modelo más simple.\n"
               "- Reducir la dimensionalidad (por ejemplo, con componentes principales) y comparar el desempeño contra el modelo completo.\n"
               "- Pronosticar a 24, 36 y 60 meses para armar el perfil completo del pozo.\n"
               "- Anticipar mejor los pozos que cierran: hoy el riesgo solo se ve en el escenario conservador.\n"
               "- Reducir el sesgo por campo: 56% de los campos queda dentro de ±10%.\n"
               "- Actualizar con la producción de 2025 y 2026 cuando esté completa.\n"
               "- Probar redes neuronales para series de tiempo (LSTM): en vez de resumir la historia del pozo en unas cuantas variables, la red lee la producción mes a mes y aprende sola la forma de la curva. Podría captar patrones que los resúmenes pierden y dar el perfil mensual completo.")
    st.subheader("Qué es la declinación de Arps")
    izq, der = st.columns([2, 3])
    with izq:
        st.markdown("Un pozo produce cada vez menos porque el yacimiento va perdiendo presión. En 1945, J. J. Arps describió esa caída con una curva de tres números:")
        st.latex(r"q(t) = \frac{q_i}{(1 + b \, D_i \, t)^{1/b}}")
        st.markdown("- **qᵢ:** con cuánto arranca la curva (barriles por día).\n"
                    "- **Dᵢ:** qué tan rápido cae al principio.\n"
                    "- **b:** si la caída se va frenando con el tiempo. Con b = 0 es *exponencial* (cae el mismo porcentaje cada mes); entre 0 y 1 es *hiperbólica* (la caída se frena); con b = 1 es *armónica* (la que más se frena).\n\n"
                    "**Cómo se usa:** se ajusta la curva a los últimos meses de cada pozo y se prolonga hacia adelante. Es el método de siempre en la industria y la referencia que el modelo tiene que vencer.\n\n"
                    "**Su límite:** solo mira la historia de ese pozo. No sabe de cierres, de pozos vecinos ni de geología, y falla cuando el pozo tiene poca historia o produce de forma irregular.")
    with der:
        t = np.arange(0, 61)
        qi, di = 1000.0, 0.08
        TIPOS = {"Exponencial (b = 0)": (0.0, "#a8480f"), "Hiperbólica (b = 0.5)": (0.5, NARANJA), "Armónica (b = 1)": (1.0, "#f9b48f")}
        curvas = pd.DataFrame({"mes": t, **{n: qi * np.exp(-di * t) if b == 0 else qi / np.power(1 + b * di * t, 1 / b) for n, (b, _) in TIPOS.items()}})
        largo = curvas.melt("mes", list(TIPOS), var_name="tipo", value_name="bpd")
        lineas = alt.Chart(largo).mark_line(strokeWidth=2.5).encode(
            x=alt.X("mes:Q", title="Meses de producción"), y=alt.Y("bpd:Q", title="Aceite (bpd)"),
            color=alt.Color("tipo:N", scale=alt.Scale(domain=list(TIPOS), range=[c for _, c in TIPOS.values()]), legend=alt.Legend(title=None, orient="top")))
        mira = alt.selection_point(name="mira", nearest=True, on="pointerover", fields=["mes"], empty=False, clear="pointerout")
        guia = alt.Chart(curvas).mark_rule(color=TINTA, strokeWidth=1).encode(x="mes:Q", opacity=alt.condition(mira, alt.value(0.55), alt.value(0)),
                                                                           tooltip=[alt.Tooltip("mes:Q", title="Mes")] + [alt.Tooltip(f"{n}:Q", title=f"{n} (bpd)", format=",.0f") for n in TIPOS]).add_params(mira)
        st.altair_chart(con_estilo(alt.layer(lineas, guia), 340), width="stretch")
        leer("Tres pozos de ejemplo que arrancan igual, con 1,000 barriles por día, y empiezan cayendo al mismo ritmo (8% al mes). Lo único que cambia es b. "
             "La exponencial sigue cayendo igual de rápido y es la que menos aceite deja; en la hiperbólica y la armónica la caída se va frenando, así que el pozo dura más. "
             "A los 5 años, la exponencial va en 8 bpd, la hiperbólica en 87 y la armónica en 172: elegir b cambia mucho el pronóstico, y ahí entra el criterio de quien ajusta.")
    st.caption("¿Algún término no queda claro? Está en la vista **Glosario**, en el menú de la izquierda.")
    st.divider()
    st.subheader("El corte elegido")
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
    leer("Cada franja de color es un campo y su altura, los barriles por día que produjo cada mes; juntas suman el total. La línea punteada es la fecha de corte: a su derecha está el año que se pronostica. "
         "Ahí, cada punto es el promedio diario de ese año: lo que dijo el modelo (azul), lo que dijo Arps (naranja) y lo que pasó de verdad (negro). Entre más cerca del negro, mejor. La banda azul va del escenario conservador al optimista.")

    izq, der = st.columns([3, 2])
    with izq:
        opciones =["Pronóstico P50"] + (["Error del modelo"] if tiene_real else [])
        color_por = st.radio("Colorear por", opciones, horizontal=True)
        m = base.dropna(subset=["x_km", "y_km"]).copy()
        m["Pronóstico P50 (bbl)"] = m["p50"].round(0)
        #tooltip: modelo contra real (y Arps), todo en barriles
        m["rango"] = m["p90"].map(lambda v: f"{v:,.0f}") + " a " + m["p10"].map(lambda v: f"{v:,.0f}")
        tooltip = [alt.Tooltip("pozo:N", title="Pozo"), alt.Tooltip("campo:N", title="Campo"), alt.Tooltip("p50:Q", title="Modelo P50 (bbl)", format=",.0f")]
        if tiene_real:
            m["dif"] = ((m["p50"] - m["real"]) / m["real"].where(m["real"] > 0)).map(lambda v: "sin dato" if pd.isna(v) else f"{v:+.1%}")
            tooltip += [alt.Tooltip("real:Q", title="Real (bbl)", format=",.0f"), alt.Tooltip("dif:N", title="Modelo contra real")]
        tooltip += [alt.Tooltip("arps:Q", title="Arps (bbl)", format=",.0f"), alt.Tooltip("rango:N", title="Rango P90 a P10 (bbl)")]
        if color_por == "Error del modelo":
            m["Error"] = np.log10((m["p50"] + 1) / (m["real"] + 1)).clip(-1, 1)
            color = alt.Color("Error:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[AZUL, "#efefef", ROJO]),
                              legend=alt.Legend(title="Pronóstico / real", values=[-1, 0, 1], labelExpr="datum.value == -1 ? '10 veces menos' : datum.value == 0 ? 'igual' : '10 veces más'"))
        else:
            color = alt.Color("Pronóstico P50 (bbl):Q", scale=alt.Scale(type="log", range=["#cce3fd", "#0e3d7e"]), legend=alt.Legend(title="P50 (bbl)", format="~s"))
        mapa = alt.Chart(m.sort_values("p50")).mark_circle(size=28, opacity=0.85, stroke="white", strokeWidth=0.4).encode(
            x=alt.X("x_km:Q", scale=alt.Scale(zero=False)), y=alt.Y("y_km:Q", scale=alt.Scale(zero=False)), color=color, tooltip=tooltip).interactive()
        st.altair_chart(sin_ejes(mapa, 440), width="stretch")
        leer("Cada punto es un pozo, en su posición relativa. Con «Pronóstico P50», entre más oscuro, más aceite se espera de ese pozo. Con «Error del modelo», azul es que el modelo se quedó corto y rojo que se pasó; gris claro es que acertó. Pasa el cursor para comparar el modelo con el real.")
    with der:
        st.subheader("Por campo")
        por_campo = base.groupby("campo").agg(Pozos=("pozo", "size"), P90=("p90", "sum"), P50=("p50", "sum"), P10=("p10", "sum"), Real=("real", lambda s: s.sum() if s.notnull().any() else np.nan)).sort_values("P50", ascending=False)
        if not tiene_real:
            por_campo = por_campo.drop(columns="Real")
        st.dataframe(por_campo.round(0), height=400, column_config={c: st.column_config.NumberColumn(format="localized") for c in ["P90", "P50", "P10", "Real"]})
        leer("Una fila por campo, en barriles de los 12 meses pronosticados: escenario conservador (P90), más probable (P50) y optimista (P10), junto a lo que se produjo de verdad. El P90 y el P10 del campo suman los de sus pozos, así que el rango sale más amplio de lo que sería en la realidad.")


# ---- VISTA 2: POZO ----
def vista_pozo():
    st.header("Pozo")
    if base.empty:
        st.info("No hay pozos con esos filtros.")
        return
    a, b = st.columns(2)
    #abrimos con el campo y el pozo de mayor pronóstico: se ve mejor la historia y la comparación
    campo = a.selectbox("Campo", base.groupby("campo")["p50"].sum().sort_values(ascending=False).index.tolist(), help="Ordenados de mayor a menor pronóstico.")
    pozos = base[base["campo"] == campo].sort_values("p50", ascending=False)
    pozo = b.selectbox("Pozo", pozos["pozo"].tolist(), help="Ordenados de mayor a menor pronóstico.")
    f = pozos[pozos["pozo"] == pozo].iloc[0]
    fecha = f["fecha_corte"]

    st.caption("Aceite que se espera de este pozo en los 12 meses siguientes a la fecha de corte, en tres escenarios.")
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
    #línea vertical que sigue al cursor: un solo tooltip con el valor de todas las curvas en ese mes
    ancho = lineas.pivot_table(index="fecha", columns="serie", values="bpd", aggfunc="first").reset_index()
    ancho = ancho.merge(banda[["fecha", "p90", "p10"]], on="fecha", how="left")
    for col in ["Real", "Arps", "Modelo"]:
        if col not in ancho:
            ancho[col] = np.nan
    cursor = alt.selection_point(name="cursor", nearest=True, on="pointerover", fields=["fecha"], empty=False, clear="pointerout")
    etiquetas = [alt.Tooltip("fecha:T", title="Mes", format="%b %Y"), alt.Tooltip("Real:Q", title="Real (bpd)", format=",.0f"), alt.Tooltip("Arps:Q", title="Arps (bpd)", format=",.0f"),
                 alt.Tooltip("Modelo:Q", title="Modelo P50 (bpd)", format=",.0f"), alt.Tooltip("p90:Q", title="Conservador P90 (bpd)", format=",.0f"), alt.Tooltip("p10:Q", title="Optimista P10 (bpd)", format=",.0f")]
    capas.append(alt.Chart(ancho).mark_rule(color=TINTA, strokeWidth=1).encode(x="fecha:T", opacity=alt.condition(cursor, alt.value(0.55), alt.value(0)), tooltip=etiquetas).add_params(cursor))
    st.altair_chart(con_estilo(alt.layer(*capas), 340), width="stretch")
    leer("Mueve el cursor sobre la gráfica: una línea vertical muestra el valor de todas las curvas en ese mes. La línea verde es lo que produjo el pozo cada mes, en barriles por día. La línea punteada es la fecha de corte: a la izquierda, lo que el modelo conocía; a la derecha, el año pronosticado. "
         "La línea naranja es la curva tradicional de Arps. La línea azul es el promedio diario que espera el modelo y la banda azul, su rango del escenario conservador al optimista. Los dos puntos comparan el promedio del año: modelo (azul) contra real (verde).")

    e = D["expl"][(D["expl"]["id_pozo"] == f["id_pozo"]) & (D["expl"]["fecha_corte"] == fecha)]
    if not e.empty:
        st.subheader("Qué movió este pronóstico")
        e = e.assign(sentido=np.where(e["efecto"] >= 0, "Sube el pronóstico", "Baja el pronóstico"), cambio=(np.expm1(e["efecto"]) * 100).round(1))
        barras = alt.Chart(e).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("cambio:Q", title="Cambio aproximado en el pronóstico (%)"), y=alt.Y("variable:N", sort=alt.EncodingSortField("efecto", op="sum", order="descending"), title=None),
            color=alt.Color("sentido:N", scale=alt.Scale(domain=["Sube el pronóstico", "Baja el pronóstico"], range=[AZUL, ROJO]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["variable", alt.Tooltip("cambio:Q", title="Cambio (%)")])
        st.altair_chart(con_estilo(barras, 230), width="stretch")
        leer("El modelo parte de suponer que el pozo seguirá produciendo igual que su último mes, y cada característica lo mueve de ahí. "
             "**Barra azul, hacia la derecha:** esa característica subió el pronóstico. **Barra roja, hacia la izquierda:** lo bajó. **Entre más larga (más lejos del cero), más pesó;** una barra corta casi no influyó. "
             "Larga no quiere decir mala ni buena: solo dice por qué el pronóstico de este pozo quedó donde quedó. Son las seis que más pesaron.")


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
    leer("Cada franja es un pozo del campo (los cinco mayores y el resto junto) y su altura, los barriles por día de cada mes. A la derecha de la línea punteada está el año pronosticado: los puntos son el promedio diario según el modelo (azul), según Arps (naranja) y el real (negro); la banda azul va del escenario conservador al optimista.")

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
    leer("Para cada fecha de corte, el aceite del campo en los 12 meses siguientes: lo que pronosticó el modelo (azul), lo que pronosticó Arps (naranja) y lo que se produjo (verde). La barra que quede más cerca de la verde es el método que acertó más ese año. El corte más reciente todavía no tiene real.")

    st.subheader("Pozos del campo")
    tabla = g[["pozo", "p90", "p50", "p10", "arps"] + (["real"] if tiene_real else [])].sort_values("p50", ascending=False).rename(columns={"pozo": "Pozo", "p90": "P90", "p50": "P50", "p10": "P10", "arps": "Arps", "real": "Real"})
    st.dataframe(tabla.set_index("Pozo").round(0), height=320, column_config={c: st.column_config.NumberColumn(format="localized") for c in ["P90", "P50", "P10", "Arps", "Real"]})
    leer("Una fila por pozo, en barriles de los 12 meses pronosticados: los tres escenarios del modelo, el pronóstico de Arps y lo que se produjo.")


@st.cache_data
def forma_pozo_nuevo(cuenca):
    """Perfil promedio (bpd por mes desde el arranque, meses 1 a 15) de los pozos nuevos reales de una cuenca."""
    t = D["tipo"][(D["tipo"]["cuenca"] == cuenca) & D["tipo"]["real"].notnull()]
    h = D["hist"][D["hist"]["id_pozo"].isin(t["id_pozo"]) & (D["hist"]["qo_bpd"] > 0)]
    inicio = h.groupby("id_pozo")["fecha"].transform("min")
    mes = (h["fecha"].dt.year - inicio.dt.year) * 12 + (h["fecha"].dt.month - inicio.dt.month) + 1
    #un mes sin registro cuenta como cero: por eso dividimos entre todos los pozos
    return (h.assign(mes=mes)[mes <= 15].groupby("mes")["qo_bpd"].sum() / h["id_pozo"].nunique()).reindex(range(1, 16)).fillna(0.0)


def curva_del_total(qo, total):
    """Declinación exponencial que parte del gasto inicial (mes 3) y cuyos meses 4 a 15 suman el total pronosticado."""
    k = np.arange(1, 13)
    tasas = np.linspace(-0.3, 3.0, 3301)
    vol = 30.4375 * qo * np.exp(-np.outer(tasas, k)).sum(axis=1)
    d = tasas[np.abs(vol - total).argmin()]
    return np.concatenate([[qo], qo * np.exp(-d * k)])   # meses 3 a 15


# ---- VISTA 4: POZO TIPO ----
def vista_pozo_tipo():
    st.header("Pozo tipo")
    st.caption(f"Producción de los meses 4 a 15 de un pozo nuevo. Modelo: {META['modelo_escenario2']}, entrenado con {META['pozos_entrenamiento_pozo_tipo']:,} pozos.")
    st.markdown("Antes de perforar un pozo hay que estimar cuánto va a producir, y todavía no tiene historia. Lo usual es suponer que se comportará como el **promedio de los pozos parecidos** que ya se perforaron: eso es el *pozo tipo convencional*. Es un promedio, no una curva de Arps: Arps necesita la historia del pozo, y un pozo nuevo no la tiene. "
                "Aquí el modelo hace esa estimación con las características del pozo nuevo: dónde está, de qué roca produce, qué tan profundo es y con cuánto arranca.")
    st.subheader("1. Describe el pozo nuevo")
    st.caption("Elige primero la zona. La formación y los demás valores se llenan solos con lo más común de esa zona; debajo de cada dato verás lo usual, para que la combinación tenga sentido. Cambia lo que quieras y el pronóstico se recalcula.")
    zonas, formaciones = D["perfil_zona"], D["perfil_formacion"]
    a, b, c = st.columns(3)
    cuenca = a.selectbox("Cuenca", sorted(zonas["cuenca"].unique()))
    z = zonas[zonas["cuenca"] == cuenca]
    provincias = sorted(z["provincia_geologica"].unique())
    #caso base al abrir: la zona marina del Pilar Reforma-Akal, la de más aceite
    provincia = b.selectbox("Provincia geológica", provincias, index=provincias.index("PILAR REFORMA-AKAL") if "PILAR REFORMA-AKAL" in provincias else 0)
    z = z[z["provincia_geologica"] == provincia]
    ubicacion = c.selectbox("Ubicación", sorted(z["ubicacion"].unique()))
    zona = z[z["ubicacion"] == ubicacion].iloc[0]
    #formaciones: primero las de esta zona, de la más a la menos común; luego el resto de la cuenca
    de_cuenca = sorted(formaciones.loc[formaciones["cuenca"] == cuenca, "formacion_productora"])
    zf = D["zona_formacion"]
    zf = zf[(zf["cuenca"] == cuenca) & (zf["provincia_geologica"] == provincia) & (zf["ubicacion"] == ubicacion) & zf["formacion_productora"].isin(de_cuenca)].sort_values("pozos", ascending=False).set_index("formacion_productora")
    comunes = zf.index.tolist()
    opciones = comunes + [f for f in de_cuenca if f not in comunes] + ["No la conozco"]
    a, b, c = st.columns(3)
    formacion = a.selectbox("Formación productora", opciones, help="La capa de roca de la que sale el aceite.",
                            format_func=lambda f: f"{f} ({int(zf.at[f, 'pozos'])} pozos en esta zona)" if f in comunes else f if f == "No la conozco" else f"{f} (no es de esta zona)")
    a.caption("Ordenadas de la más a la menos común en esta zona." if comunes else "No hay una formación común en esta zona; elige «No la conozco» si dudas.")
    #lo usual para esa formación en esta zona; si no hay, lo usual de la zona
    if formacion in comunes:
        usual = {"n": int(zf.at[formacion, "pozos"]), "p10": zf.at[formacion, "qo_p10"], "p50": zf.at[formacion, "qo_p50"], "p90": zf.at[formacion, "qo_p90"], "prof": zf.at[formacion, "prof_total_m"], "de": "esta formación y zona"}
    else:
        usual = {"n": int(zona["pozos"]), "p10": zona["qo_p10"], "p50": zona["qo_inicial_mediana"], "p90": zona["qo_p90"], "prof": zona["prof_total_m"], "de": "esta zona"}
    prof_usual = usual["prof"] if pd.notnull(usual["prof"]) else zona["prof_total_m"]
    trayectoria = b.selectbox("Trayectoria", ["Direccional", "Horizontal", "Vertical", "No la conozco"], help="La forma del pozo: recto hacia abajo, inclinado o acostado dentro de la roca.")
    profundidad = c.number_input("Profundidad total (m)", 200, 9000, int(prof_usual) if pd.notnull(prof_usual) else 3000, step=100)
    if pd.notnull(prof_usual):
        c.caption(f"Lo usual en {usual['de']}: unos {prof_usual:,.0f} m.")
    a, b, c = st.columns(3)
    qo = a.number_input("Gasto inicial (bpd)", 1, 30000, int(max(1, usual["p50"])), help="Cuántos barriles por día da el pozo al arrancar: el mayor de sus primeros 3 meses. Es el dato que más pesa en el pronóstico.")
    a.caption(f"Lo usual en {usual['de']}: de {usual['p10']:,.0f} a {usual['p90']:,.0f} bpd ({usual['n']} pozos).")
    con_reservas = b.checkbox("El campo tiene reservas 1P", help="Reservas 1P: el aceite que se considera casi seguro de recuperar en el campo.", value=pd.notnull(zona["log_reservas_1p_recuperables"]))
    recuperable = c.number_input("Reserva 1P recuperable del campo (MMb)", 0.0, 20000.0, float(round(np.expm1(zona["log_reservas_1p_recuperables"]), 1)) if pd.notnull(zona["log_reservas_1p_recuperables"]) else 50.0, disabled=not con_reservas)
    #avisos de combinaciones poco creíbles
    if formacion not in comunes and formacion != "No la conozco":
        st.warning(f"**{formacion}** no es una formación de esta zona. El pozo tipo convencional se calcula con pozos de esa formación en otras zonas de la cuenca, así que la comparación puede no tener sentido. Las formaciones de esta zona están al inicio de la lista.")
    if qo < 0.5 * usual["p10"] or qo > 2 * usual["p90"]:
        st.warning(f"Un gasto inicial de {qo:,.0f} bpd es raro para {usual['de']} (lo usual: de {usual['p10']:,.0f} a {usual['p90']:,.0f} bpd). El modelo vio pocos pozos así: toma el pronóstico con reserva.")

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
    st.subheader("2. Cuánto produciría en su primer año")
    st.caption("Aceite de los meses 4 a 15 del pozo (los tres primeros meses son de arranque y no se cuentan).")
    conv = float(ref["analogos_promedio"].iat[0])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Conservador (P90)", miles(p90), help="Casi seguro produce esto o más.")
    c2.metric("Más probable (P50)", miles(p50), delta=f"unos {p50 / 365:,.0f} bpd en promedio", delta_color="off")
    c3.metric("Optimista (P10)", miles(p10), help="Solo 1 de cada 10 pozos así lo supera.")
    c4.metric("Pozo tipo convencional", miles(conv), delta=f"el modelo: {p50 / conv - 1:+.0%}" if conv > 0 else None, delta_color="off", help=f"Promedio de {origen}.")

    #perfil mes a mes en áreas: una gráfica por método, con la misma escala para comparar tamaños
    st.markdown("**Cómo se vería mes a mes**")
    forma = forma_pozo_nuevo(cuenca)
    vol_forma = float(forma.loc[4:15].sum() * 30.4375)
    conv_mes = forma.to_numpy() * conv / vol_forma if vol_forma > 0 else np.zeros(15)
    #los dos primeros meses son la subida de arranque (misma forma que los pozos reales), hasta llegar al gasto inicial en el mes 3
    subida = np.minimum(forma.loc[1:2].to_numpy() / max(forma.loc[1:3].max(), 1e-9), 1.0) * qo
    ESCENARIOS = {"Optimista (P10)": ("#cfe3fb", p10), "Más probable (P50)": ("#7db3ee", p50), "Conservador (P90)": (AZUL, p90)}
    mod = pd.DataFrame({"mes": np.arange(1, 16), **{n: np.concatenate([subida, curva_del_total(qo, v)]) for n, (_, v) in ESCENARIOS.items()}})
    tope = float(max(mod["Optimista (P10)"].max(), conv_mes.max(), 1.0)) * 1.08
    eje_m = alt.X("mes:Q", title="Meses desde que arranca el pozo", scale=alt.Scale(domain=[1, 15], nice=False), axis=alt.Axis(values=list(range(1, 16)), format="d"))
    eje_q = alt.Y("bpd:Q", title="Aceite (bpd)", scale=alt.Scale(domain=[0, tope], nice=False))
    izq, der = st.columns(2)
    with izq:
        st.markdown(f"Pozo tipo convencional: **{miles(conv)}**")
        dc = pd.DataFrame({"mes": np.arange(1, 16), "bpd": conv_mes})
        lupa_c = alt.selection_point(name="lupa_c", nearest=True, on="pointerover", fields=["mes"], empty=False, clear="pointerout")
        area_c = alt.Chart(dc).mark_area(color=NARANJA, opacity=0.85, line={"color": NARANJA}).encode(x=eje_m, y=eje_q)
        guia_c = alt.Chart(dc).mark_rule(color=TINTA, strokeWidth=1).encode(x="mes:Q", opacity=alt.condition(lupa_c, alt.value(0.55), alt.value(0)),
                                                                           tooltip=[alt.Tooltip("mes:Q", title="Mes"), alt.Tooltip("bpd:Q", title="Convencional (bpd)", format=",.0f")]).add_params(lupa_c)
        st.altair_chart(con_estilo(alt.layer(area_c, guia_c), 320), width="stretch")
    with der:
        st.markdown(f"Tu pozo según el modelo: **{miles(p50)}** (de {miles(p90)} a {miles(p10)})")
        largo = mod.melt("mes", list(ESCENARIOS), var_name="escenario", value_name="bpd")
        escala_e = alt.Scale(domain=list(ESCENARIOS), range=[c for c, _ in ESCENARIOS.values()])
        #del más grande al más chico, para que ninguno tape a otro
        areas_m = [alt.Chart(largo[largo["escenario"] == n]).mark_area(stroke="white", strokeWidth=1).encode(x=eje_m, y=eje_q, color=alt.Color("escenario:N", scale=escala_e, legend=alt.Legend(title=None, orient="top"))) for n in ESCENARIOS]
        lupa_m = alt.selection_point(name="lupa_m", nearest=True, on="pointerover", fields=["mes"], empty=False, clear="pointerout")
        guia_m = alt.Chart(mod).mark_rule(color=TINTA, strokeWidth=1).encode(x="mes:Q", opacity=alt.condition(lupa_m, alt.value(0.55), alt.value(0)),
                                                                            tooltip=[alt.Tooltip("mes:Q", title="Mes")] + [alt.Tooltip(f"{n}:Q", title=f"{n} (bpd)", format=",.0f") for n in reversed(list(ESCENARIOS))]).add_params(lupa_m)
        st.altair_chart(con_estilo(alt.layer(*areas_m, guia_m), 320), width="stretch")
    leer("Cada gráfica es la producción del pozo nuevo mes a mes; **el área pintada son los barriles**: entre más área, más aceite. Las dos usan la misma escala, así que se comparan a simple vista. "
         "**Naranja:** el pozo tipo convencional. Es solo un promedio de lo que produjeron los pozos nuevos de la misma formación y cuenca, no una curva de Arps; por eso no cambia aunque cambies tu pozo. "
         "**Azul:** tu pozo según el modelo, en tres escenarios encimados: el azul fuerte es lo casi seguro (conservador), el azul medio lo más probable y el azul claro lo optimista. "
         "Ojo: el modelo pronostica el total de los meses 4 a 15; la forma de la curva es una declinación supuesta para repartir ese total entre los meses.")

    st.markdown("**Tu pozo entre los pozos reales**")
    #el pozo nuevo entre los pozos reales de la cuenca: gasto inicial contra lo que produjeron
    reales = D["tipo"][(D["tipo"]["cuenca"] == cuenca) & (D["tipo"]["real"] > 0) & (D["tipo"]["qo_inicial"] > 0)]
    piso = 100.0
    ex, ey = alt.Scale(type="log"), alt.Scale(type="log", domainMin=piso, clamp=True)
    fondo = alt.Chart(reales).mark_circle(size=34, color=GRIS, opacity=0.45).encode(
        x=alt.X("qo_inicial:Q", scale=ex, title="Gasto inicial (barriles por día)", axis=alt.Axis(format="~s")), y=alt.Y("real:Q", scale=ey, title="Aceite del primer año (bbl)", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("pozo:N", title="Pozo real"), alt.Tooltip("campo:N", title="Campo"), alt.Tooltip("qo_inicial:Q", title="Gasto inicial (bpd)", format=",.0f"), alt.Tooltip("real:Q", title="Produjo (bbl)", format=",.0f")])
    mio = pd.DataFrame([{"qo": float(qo), "p90": max(p90, piso), "p50": max(p50, piso), "p10": max(p10, piso), "v90": p90, "v50": p50, "v10": p10, "nombre": "Tu pozo"}])
    info = [alt.Tooltip("v90:Q", title="Conservador P90 (bbl)", format=",.0f"), alt.Tooltip("v50:Q", title="Más probable P50 (bbl)", format=",.0f"), alt.Tooltip("v10:Q", title="Optimista P10 (bbl)", format=",.0f")]
    rango = alt.Chart(mio).mark_rule(color=AZUL, strokeWidth=5, opacity=0.45, strokeCap="round").encode(x=alt.X("qo:Q", scale=ex), y=alt.Y("p90:Q", scale=ey), y2="p10:Q", tooltip=info)
    punto = alt.Chart(mio).mark_point(size=260, filled=True, color=AZUL, opacity=1, stroke="white", strokeWidth=2).encode(x="qo:Q", y="p50:Q", tooltip=info)
    nombre = alt.Chart(mio).mark_text(align="left", dx=12, fontWeight="bold", color=AZUL, fontSize=13).encode(x="qo:Q", y="p50:Q", text="nombre:N")
    linea = pd.DataFrame([{"y": max(conv, piso), "texto": "Pozo tipo convencional (promedio de pozos parecidos)"}])
    regla = alt.Chart(linea).mark_rule(color=NARANJA, strokeDash=[6, 4], strokeWidth=2).encode(y=alt.Y("y:Q", scale=ey))
    rotulo = alt.Chart(linea).mark_text(align="left", baseline="bottom", dy=-4, color=NARANJA, fontSize=12).encode(x=alt.value(6), y="y:Q", text="texto:N")
    st.altair_chart(con_estilo(alt.layer(fondo, regla, rotulo, rango, punto, nombre), 420), width="stretch")
    leer(f"Cada punto gris es un pozo real que empezó a producir entre 2017 y 2024 en esta cuenca ({len(reales):,} pozos): hacia la derecha, arrancó con más barriles por día; hacia arriba, produjo más en su primer año. "
         "El punto azul es tu pozo: su altura es el valor más probable y la barra azul va del escenario conservador al optimista. Si queda entre los grises de su misma vertical, el pronóstico se parece a lo que hicieron pozos que arrancaron igual. "
         "La línea naranja es el pozo tipo convencional: un solo número para todos, sin importar con cuánto arranca cada pozo; por eso se equivoca más. Las dos escalas van de 10 en 10 veces.")
    if p90 < 0.1 * p50:
        st.caption("El escenario conservador sale muy bajo porque algunos pozos nuevos casi no producen (cerca de 6 de cada 100): ese riesgo existe en cualquier pozo.")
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

    leer("Aquí se mide qué tan bien pronostica el modelo en años que no vio al entrenar. El WAPE es el error como porcentaje de lo producido (menor es mejor). La cobertura es qué tan seguido el valor real cayó dentro del rango entre el escenario conservador y el optimista: lo ideal es 80%. "
         "«Campos dentro de ±10%» cuenta en cuántos campos la suma pronosticada quedó a menos de 10% de la real.")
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
        leer("El error del modelo (azul) y de Arps (naranja) por tipo de pozo. **Entre más larga la barra, peor:** más error. Donde la azul es más corta que la naranja, gana el modelo. "
             "Sirve para ver dónde ayuda más: por ejemplo, en pozos con poca historia o que estuvieron cerrados algunos meses.")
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
        leer("Revisa si los escenarios dicen la verdad. Si son honestos, el valor real queda por debajo del conservador 10% de las veces, del medio 50% y del optimista 90%: los puntos caen sobre la diagonal. El modelo (azul) la sigue de cerca; Arps (naranja) se aleja porque su rango es demasiado estrecho.")

    izq, der = st.columns(2)
    with izq:
        st.subheader("Modelos comparados")
        comp = D["comp1"][["WAPE %", "MAE (bbl)", "sesgo total %", "cobertura P90-P10 %"]].rename(columns={"WAPE %": "WAPE (%)", "sesgo total %": "Sesgo (%)", "cobertura P90-P10 %": "Cobertura (%)"})
        st.dataframe(comp.round(1), column_config={"MAE (bbl)": st.column_config.NumberColumn(format="localized")})
        leer("Todos los métodos probados, con toda la prueba y sin filtros. WAPE y MAE son medidas de error (menor es mejor); el sesgo dice si el método pronostica de más (+) o de menos (−) en total; la cobertura ideal es 80%.")
    with der:
        st.subheader("Dónde gana Arps")
        gana_arps = (real - prueba["arps"]).abs() < (real - prueba["p50"]).abs()
        st.metric("Pozos donde Arps acierta más", f"{gana_arps.mean():.1%}")
        st.caption("El modelo no es mejor en cada pozo: en los pozos estables, una curva plana es difícil de mejorar. Su ventaja está en los pozos con poca historia o con cierres, y en dar un rango creíble.")
        imp = D["importancia"].head(8)
        barras = alt.Chart(imp).mark_bar(cornerRadiusEnd=4, color=AZUL, height=16).encode(x=alt.X("porcentaje:Q", title="Peso en los pronósticos (%)"), y=alt.Y("variable:N", sort="-x", title=None), tooltip=["variable", alt.Tooltip("porcentaje:Q", title="%")])
        st.altair_chart(con_estilo(barras, 240), width="stretch")
        leer("Las características del pozo que más usa el modelo, en todos los pozos juntos. **Entre más larga la barra, más pesa** esa característica en los pronósticos. Aquí larga no es buena ni mala: dice en qué se fija el modelo.")


# ---- VISTA 6: GLOSARIO ----
GLOSARIO = {
    "El pozo y su producción": [
        ("Pozo", "La perforación por la que sale el aceite del subsuelo."),
        ("Campo", "Grupo de pozos que producen del mismo yacimiento o de yacimientos vecinos."),
        ("Yacimiento", "La roca del subsuelo que guarda el aceite."),
        ("Barril (bbl)", "Unidad de volumen del aceite: 159 litros. MMbbl o MMb son millones de barriles."),
        ("Barriles por día (bpd)", "Cuánto produce un pozo en un día. Aquí es el promedio diario de cada mes."),
        ("Gasto", "La forma petrolera de decir «ritmo de producción»: los barriles por día."),
        ("Gasto inicial", "Con cuánto arranca un pozo: el mayor gasto de sus primeros 3 meses."),
        ("Producción acumulada", "Todo el aceite que ha dado un pozo desde que empezó."),
        ("Declinación", "La caída natural de la producción de un pozo con el tiempo, conforme el yacimiento pierde presión."),
        ("Meses cerrado", "Meses en que el pozo no produjo, por reparación, falla o decisión de operación."),
        ("Relación gas-aceite (RGA)", "Cuánto gas sale por cada barril de aceite. Si sube mucho, el pozo suele estar perdiendo fuerza."),
        ("Corte de agua", "Qué parte de lo que sale del pozo es agua. Entre más agua, menos aceite."),
        ("Trayectoria", "La forma del pozo: vertical (recto), direccional (inclinado) u horizontal (acostado dentro de la roca)."),
    ],
    "Geología y reservas": [
        ("Cuenca", "Región grande donde se acumuló el petróleo: Cuencas del Sureste, Tampico-Misantla, Veracruz, Burgos."),
        ("Provincia geológica", "Zona con la misma historia geológica dentro de una cuenca."),
        ("Formación productora", "La capa de roca, con nombre propio, de la que produce el pozo."),
        ("Edad geológica", "Hace cuántos millones de años se formó esa roca (Jurásico, Cretácico, Paleógeno, Neógeno)."),
        ("Litología", "El tipo de roca: carbonatos (calizas) o siliciclásticas (arenas)."),
        ("Porosidad", "Qué parte de la roca son huecos donde cabe el aceite."),
        ("Permeabilidad", "Qué tan fácil se mueve el aceite por la roca."),
        ("°API", "Qué tan ligero es el aceite: a mayor número, más ligero y más fácil de producir."),
        ("Reservas 1P", "El aceite que se considera casi seguro de recuperar en un campo."),
        ("Reserva remanente", "Lo que falta por producir de esa reserva."),
        ("Reserva recuperable", "El total que se espera sacar del campo: lo ya producido más lo remanente."),
    ],
    "El pronóstico": [
        ("Fecha de corte", "El día desde el que se pronostica. El modelo solo conoce lo que pasó antes."),
        ("Pronóstico a 12 meses", "El aceite total que dará el pozo en los 12 meses siguientes a la fecha de corte."),
        ("P50", "El valor más probable: la mitad de las veces se produce más y la mitad, menos."),
        ("P90", "Escenario conservador: hay 90% de probabilidad de producir eso o más."),
        ("P10", "Escenario optimista: solo hay 10% de probabilidad de superarlo."),
        ("Rango P90 a P10", "La banda entre el escenario conservador y el optimista. Debe contener el valor real unas 8 de cada 10 veces."),
        ("Arps (curva de declinación)", "El método tradicional: se ajusta una curva a la caída de la producción de cada pozo y se prolonga hacia adelante."),
        ("Pronóstico ingenuo", "Suponer que el pozo seguirá produciendo igual que su último mes. Sirve de referencia mínima."),
        ("Pozo tipo", "El pozo promedio que se espera al perforar donde todavía no hay historia."),
        ("Análogos", "Pozos parecidos ya perforados (misma formación y cuenca). Su promedio es el pozo tipo convencional."),
    ],
    "Los modelos": [
        ("Aprendizaje supervisado", "Un modelo que aprende de casos pasados donde ya se conoce la respuesta, para predecir casos nuevos."),
        ("Entrenamiento y prueba", "El modelo aprende con unos años (2017 a 2021) y se califica con otros que no vio (2022 a 2024)."),
        ("Variable", "Cada característica del pozo que el modelo usa para pronosticar."),
        ("Ridge", "Regresión lineal con un freno para que ninguna variable pese de más. Es el modelo sencillo y explicable."),
        ("Random Forest", "Muchos árboles de decisión que votan; cada árbol hace preguntas del tipo «¿produce más de 100 bpd?»."),
        ("LightGBM y XGBoost", "Árboles en secuencia: cada uno corrige los errores del anterior (gradient boosting)."),
        ("Regresión por cuantiles", "La técnica que da los escenarios: en vez de un solo número, el modelo aprende el conservador, el medio y el optimista."),
        ("Qué movió el pronóstico (SHAP)", "Reparte el pronóstico de un pozo entre sus variables: cuánto lo subió o lo bajó cada una."),
        ("LSTM", "Red neuronal para series de tiempo: lee la producción mes a mes, en orden. Es un paso futuro, no se usó aquí."),
    ],
    "Cómo se mide": [
        ("WAPE", "Error del pronóstico como porcentaje de lo producido: suma de los errores entre suma de lo real. Entre menor, mejor."),
        ("MAE", "Error promedio por pozo, en barriles."),
        ("R²", "Qué tanto de las diferencias entre pozos explica el modelo: 1 es perfecto, 0 es no explicar nada."),
        ("Sesgo", "Si el método pronostica de más (+) o de menos (−) al sumar todos los pozos."),
        ("Sesgo por campo", "Lo mismo, campo por campo. La meta es quedar dentro de ±10%."),
        ("Cobertura", "Qué tan seguido el valor real cae dentro del rango P90 a P10. Lo ideal es 80%."),
        ("Calibración", "Que los escenarios digan la verdad: que el P90 se supere 9 de cada 10 veces y el P10, 1 de cada 10."),
        ("Nombres ficticios", "Los pozos y campos aparecen como POZO-00001 o CAMPO-0001; no son sus nombres reales."),
    ],
}


def vista_glosario():
    st.header("Glosario")
    st.caption("Los términos del tablero, en palabras sencillas.")
    for tema, terminos in GLOSARIO.items():
        st.subheader(tema)
        st.markdown("\n".join(f"- **{t}.** {d}" for t, d in terminos))


{"Resumen": vista_resumen, "Pozo": vista_pozo, "Campo": vista_campo, "Pozo tipo": vista_pozo_tipo, "Desempeño del modelo": vista_desempeño, "Glosario": vista_glosario}[vista]()
