"""Nombres de campo: una sola regla para todo el proyecto, porque el mismo campo viene escrito distinto en cada fuente ('ALFA-BETA', 'Alfa Beta').
Aquí normalizamos el nombre, armamos el glosario y traducimos cualquier nombre al campo unificado."""
#archivos en data/ref/: glosario_campos.csv lo genera el notebook 00 y equivalencias_campos.csv se edita a mano
from pathlib import Path
import difflib
import re
import unicodedata

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_REF = RAIZ / "data" / "ref"
F_GLOSARIO = DIR_REF / "glosario_campos.csv"
F_EQUIVALENCIAS = DIR_REF / "equivalencias_campos.csv"

#valores que significan "sin campo"
SIN_CAMPO = {"", "NODISPONIBLE", "ND", "SINCAMPO", "NOAPLICA"}

#columnas del glosario que traen un nombre de campo, y la fuente a la que pertenecen
COLUMNAS_FUENTE = {
    "inventario": "inventario",
    "reservas_oficial": "reservas",
    "reservas_sih": "reservas",
    "prod_campos_oficial": "prod_campos",
    "prod_campos_sih": "prod_campos",
    "yacimientos": "yacimientos",
    "shp_zonas_nombre": "shp_zonas",
    "shp_zonas_camp_csv": "shp_zonas",
    "shp_campos_2024": "shp_campos",
    "dgmpb_2026": "dgmpb",
}
#de dónde sale el nombre canónico, en orden de preferencia
COLUMNAS_OFICIALES = ["reservas_oficial", "prod_campos_oficial"]

_cache = {}


def normalizar_campo(nombre):
    """Regresa la llave alfanumérica del campo (mayúsculas, sin acentos, solo letras y números) o None si viene vacío o 'NO DISPONIBLE'."""
    #de paso se van espacios, guiones y el asterisco inicial que traen algunos nombres
    if nombre is None or pd.isna(nombre):
        return None
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return None if s in SIN_CAMPO else s


def _nombre_simple(nombre):
    """Mayúsculas, sin acentos y sin asterisco, pero dejando espacios y guiones."""
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"\s+", " ", s.replace("*", "")).strip()


def cargar_equivalencias(ruta=F_EQUIVALENCIAS):
    """Lee las equivalencias manuales (columnas: nombre_fuente, fuente, nombre_canonico, motivo)."""
    #fuente puede ser 'todas'. nombre_canonico vacío = el nombre no es de ningún campo
    #varios campos separados por '|' ('Campo A | Campo B') = el nombre se reparte entre ellos, no se traduce a uno solo (ver repartos)
    #si es el mismo nombre = el campo ya se revisó y es distinto de los que se le parecen
    if not Path(ruta).exists():
        return pd.DataFrame(columns=["nombre_fuente", "fuente", "nombre_canonico", "motivo"])
    return pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _tabla_equivalencias(equivalencias=None):
    """Regresa {(llave del nombre, fuente): destino}; el destino es la llave del campo, None (sin equivalencia) o una tupla (reparto)."""
    if equivalencias is None:
        if "equiv" not in _cache:
            _cache["equiv"] = _tabla_equivalencias(cargar_equivalencias())
        return _cache["equiv"]
    tabla = {}
    for fila in equivalencias.itertuples(index=False):
        llave = normalizar_campo(fila.nombre_fuente)
        if llave is not None:
            if "|" in fila.nombre_canonico:
                destino = tuple(normalizar_campo(n) for n in fila.nombre_canonico.split("|"))
            else:
                destino = normalizar_campo(fila.nombre_canonico)
            tabla[(llave, fila.fuente.strip().lower() or "todas")] = destino
    return tabla


def repartos(fuente=None, equivalencias=None, salida="campo_id"):
    """Regresa los nombres que se reparten entre varios campos: {llave del nombre: [campo_id de cada destino]}."""
    #en qué proporción se reparte lo decide el notebook que usa el dato
    glosario = cargar_glosario()
    resultado = {}
    for (llave, f), destino in _tabla_equivalencias(equivalencias).items():
        if isinstance(destino, tuple) and (fuente is None or f in (str(fuente).lower(), "todas")):
            resultado[llave] = [d if salida == "llave_alfanumerica" else glosario.at[d, salida] for d in destino]
    return resultado


def resolver_llave(nombre, fuente=None, equivalencias=None):
    """Regresa (llave del campo unificado, es_manual); la llave es None si el nombre viene vacío o una equivalencia dice que no es de ningún campo."""
    llave = normalizar_campo(nombre)
    if llave is None:
        return None, False
    tabla = _tabla_equivalencias(equivalencias)
    for f in (str(fuente).lower() if fuente else None, "todas"):
        if f and (llave, f) in tabla:
            destino = tabla[(llave, f)]
            return (None if isinstance(destino, tuple) else destino), True
    return llave, False


def cargar_glosario(ruta=F_GLOSARIO):
    """Lee el glosario de campos, con la llave alfanumérica como índice."""
    if "glosario" not in _cache or ruta != F_GLOSARIO:
        g = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("llave_alfanumerica")
        if ruta != F_GLOSARIO:
            return g
        _cache["glosario"] = g
    return _cache["glosario"]


def recargar():
    """Olvida el glosario y las equivalencias en memoria (para después de editarlos)."""
    _cache.clear()


def mapear_campo(nombre, fuente=None, salida="campo_id"):
    """Traduce un nombre de campo de cualquier fuente al campo unificado; regresa None si no está en el glosario."""
    #fuente ('inventario', 'reservas', 'prod_campos', 'yacimientos', 'shp_zonas', 'shp_campos' o 'dgmpb'): solo sirve para las equivalencias manuales de esa fuente
    #salida: 'campo_id' (por omisión), 'nombre_canonico' o 'llave_alfanumerica'
    llave, _ = resolver_llave(nombre, fuente)
    glosario = cargar_glosario()
    if llave is None or llave not in glosario.index:
        return None
    return llave if salida == "llave_alfanumerica" else glosario.at[llave, salida]


def mapear_campos(serie, fuente=None, salida="campo_id"):
    """Lo mismo que `mapear_campo`, pero para una columna completa."""
    unicos = {n: mapear_campo(n, fuente, salida) for n in pd.unique(serie.dropna())}
    return serie.map(unicos).astype("object").where(serie.notna(), None)


def construir_glosario(fuentes, equivalencias, glosario_previo=None):
    """Arma el glosario (una fila por campo); regresa (glosario, nombres que una equivalencia dejó sin campo o repartió entre varios)."""
    #fuentes: lista de (columna del glosario, nombres tal como vienen, nombres que definen a qué campo pertenece)
    #la columna puede ser una de COLUMNAS_FUENTE o una extra, como 'shp_zonas_id_campo'
    #glosario_previo: el glosario anterior, para conservar los campo_id ya asignados
    tabla = _tabla_equivalencias(equivalencias)
    registros, sin_equivalencia = [], []
    for columna, nombres, nombres_llave in fuentes:
        fuente = COLUMNAS_FUENTE.get(columna, columna.split("_id_")[0])
        pares = pd.DataFrame({"valor": nombres, "base": nombres_llave}).dropna().drop_duplicates()
        for valor, base in pares.itertuples(index=False):
            llave_base = normalizar_campo(base)
            if llave_base is None:
                continue
            llave, manual = llave_base, False
            for f in (fuente, "todas"):
                if (llave_base, f) in tabla:
                    llave = tabla[(llave_base, f)]
                    manual = llave != llave_base   # nombre = sí mismo: solo marca que ya se revisó
                    break
            if llave is None or isinstance(llave, tuple):
                sin_equivalencia.append({"fuente": fuente, "nombre": str(valor), "tipo": "sin equivalencia" if llave is None else "se reparte entre varios campos"})
                continue
            registros.append({"llave": llave, "columna": columna, "valor": str(valor).strip(), "llave_base": llave_base, "manual": manual})
    reg = pd.DataFrame(registros)

    columnas = list(dict.fromkeys(c for c, _, _ in fuentes))
    glosario = (
        reg.groupby(["llave", "columna"])["valor"].agg(lambda s: " | ".join(sorted(set(s)))).unstack("columna")
        .reindex(columns=columnas).fillna("")
    )

    canonico, metodo, notas = {}, {}, {}
    for llave, g in reg.groupby("llave"):
        nota = []
        #nombre canónico: el CAMPO_OFICIAL de la CNH; si no hay, el nombre más completo
        propios = g[g.llave_base == llave]
        oficial = propios[propios.columna.isin(COLUMNAS_OFICIALES)].sort_values("columna", key=lambda s: s.map(COLUMNAS_OFICIALES.index))
        if len(oficial):
            canonico[llave] = oficial.valor.iloc[0]
        else:
            cand = g[g.columna.isin(COLUMNAS_FUENTE)].copy()
            cand["v"] = cand.valor.str.replace("*", "", regex=False).str.strip()
            #preferimos el nombre con minúsculas (trae acentos) y, después, el más largo
            cand = cand.assign(mixto=~cand.v.str.isupper(), largo=cand.v.str.len()).sort_values(["mixto", "largo"], ascending=False)
            canonico[llave] = cand.v.iloc[0]
            nota.append(f"Sin CAMPO_OFICIAL de la CNH: nombre canónico tomado de {cand.columna.iloc[0]}")
        #método
        nombres_g = g[g.columna.isin(COLUMNAS_FUENTE)]
        if g.manual.any():
            metodo[llave] = "manual"
            unidos = sorted(set(nombres_g.loc[nombres_g.manual, "valor"]))
            nota.append("Equivalencia manual: " + ", ".join(unidos))
        elif nombres_g.valor.map(_nombre_simple).nunique() <= 1:
            metodo[llave] = "exacto"
        else:
            metodo[llave] = "llave_alfanumerica"
        fuentes_g = sorted(set(nombres_g.columna.map(COLUMNAS_FUENTE)))
        if len(fuentes_g) == 1:
            nota.append(f"Solo aparece en: {fuentes_g[0]}")
        notas[llave] = nota

    # ---- DUDOSOS ----
    #campos de una sola fuente que se parecen a otro campo. Aquí no se resuelven, solo se marcan
    llaves = sorted(canonico)
    n_fuentes = reg[reg.columna.isin(COLUMNAS_FUENTE)].assign(f=lambda t: t.columna.map(COLUMNAS_FUENTE)).groupby("llave").f.nunique()
    #comparamos contra todas las escrituras conocidas, también las unidas a mano
    alias = reg[reg.columna.isin(COLUMNAS_FUENTE)].drop_duplicates("llave_base").set_index("llave_base").llave.to_dict()
    revisados = {k for (k, _), destino in tabla.items() if destino == k}
    for llave in revisados & set(llaves):
        notas[llave].append("Revisado: es un campo distinto (ver equivalencias_campos.csv)")
    for llave in llaves:
        if n_fuentes.get(llave, 0) > 1 or llave in revisados:
            continue
        parecidos = []
        for k, destino in alias.items():
            if destino == llave or destino in parecidos:
                continue
            empieza = min(len(k), len(llave)) >= 4 and (k.startswith(llave) or llave.startswith(k))
            contiene = len(k) >= 5 and k in llave
            if empieza or contiene:
                parecidos.append(destino)
        parecidos += [k for k in difflib.get_close_matches(llave, llaves, n=4, cutoff=0.88) if k != llave and k not in parecidos]
        if parecidos:
            notas[llave].append("REVISAR: se parece a " + ", ".join(canonico[k] for k in parecidos[:4]))
    #otro dudoso: el shapefile con zonas trae un camp_csv que apunta a otro campo
    if "shp_zonas_camp_csv" in glosario:
        for llave, valor in glosario["shp_zonas_camp_csv"].items():
            otras = [v for v in valor.split(" | ") if v and resolver_llave(v, "shp_zonas", equivalencias)[0] != llave]
            if otras:
                notas[llave].append("REVISAR: camp_csv del shapefile con zonas dice " + ", ".join(otras))

    glosario.insert(0, "nombre_canonico", pd.Series(canonico))
    glosario["metodo"] = pd.Series(metodo)
    glosario["notas"] = pd.Series({k: ". ".join(v) for k, v in notas.items()})
    glosario = glosario.sort_index()

    #campo_id: los ya asignados se quedan; los campos nuevos toman los números siguientes
    previos = {} if glosario_previo is None else glosario_previo["campo_id"].to_dict()
    siguiente = max([int(v.split("-")[1]) for v in previos.values()], default=0) + 1
    ids = []
    for llave in glosario.index:
        if llave not in previos:
            previos[llave] = f"CAM-{siguiente:04d}"
            siguiente += 1
        ids.append(previos[llave])
    glosario.insert(0, "campo_id", ids)
    glosario = glosario.reset_index().rename(columns={"llave": "llave_alfanumerica"})
    orden = ["campo_id", "nombre_canonico", "llave_alfanumerica"] + columnas + ["metodo", "notas"]
    return glosario[orden], pd.DataFrame(sin_equivalencia, columns=["fuente", "nombre", "tipo"]).drop_duplicates()
