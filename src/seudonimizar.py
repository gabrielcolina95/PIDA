"""Seudonimización: en todo lo que se entrega, ningún pozo ni campo sale con su nombre real.
Los nombres ficticios se asignan UNA sola vez y se guardan en data/ref/, que NO se sube a ningún lado."""
#campo: campo_ficticio (CAMPO-0001...). pozo: id_pozo (primeros 8 caracteres del SHA-256 del Identificador) y pozo_ficticio (POZO-00001...)
#el orden es aleatorio con semilla fija (no alfabético, para que el número no delate el nombre)
#nunca se regeneran: si salen pozos o campos nuevos, toman los números siguientes
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_REF = RAIZ / "data" / "ref"
F_CAMPOS = DIR_REF / "campos_ficticios.csv"
F_POZOS = DIR_REF / "pozos_ficticios.csv"
SEMILLA = 20261129

#columnas que identifican a un pozo o a un campo, o que dejan ubicarlo: nunca salen
COLUMNAS_SENSIBLES = ["Identificador", "nombre", "nombre_norm", "campo_id", "campo", "latitud", "longitud", "asignacion"]

_cache = {}


def id_pozo(identificador):
    """Primeros 8 caracteres del SHA-256 del Identificador del pozo."""
    return hashlib.sha256(str(int(identificador)).encode("utf-8")).hexdigest()[:8]


def _asignar(llaves, archivo, col_llave, col_ficticio, prefijo, ancho, extra=None):
    """Asigna nombres ficticios a las llaves que aún no tienen y guarda la tabla."""
    #las ya asignadas conservan su nombre; las nuevas se barajan con la semilla fija y toman los números que siguen al mayor ya usado
    llaves = pd.Index(pd.unique(pd.Series(llaves).dropna()))
    if archivo.exists():
        tabla = pd.read_csv(archivo, dtype=str, encoding="utf-8-sig")
    else:
        tabla = pd.DataFrame(columns=[col_llave, col_ficticio])
    nuevas = llaves[~llaves.astype(str).isin(tabla[col_llave])].astype(str).sort_values()
    if len(nuevas):
        usados = tabla[col_ficticio].str.split("-").str[-1].astype(int).max() if len(tabla) else 0
        orden = np.random.default_rng(SEMILLA + len(tabla)).permutation(len(nuevas))
        agregar = pd.DataFrame({col_llave: nuevas[orden], col_ficticio: [f"{prefijo}-{usados + i + 1:0{ancho}d}" for i in range(len(nuevas))]})
        if extra is not None:
            for nombre, funcion in extra.items():
                agregar[nombre] = agregar[col_llave].map(funcion)
        tabla = pd.concat([tabla, agregar], ignore_index=True)
        archivo.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(archivo, index=False, encoding="utf-8-sig")
    _cache.clear()
    return tabla, len(nuevas)


def actualizar_campos(campo_ids):
    """Asigna `campo_ficticio` (CAMPO-0001...) a los campo_id que aún no lo tienen. Regresa (tabla, campos nuevos)."""
    return _asignar(campo_ids, F_CAMPOS, "campo_id", "campo_ficticio", "CAMPO", 4)


def actualizar_pozos(identificadores):
    """Asigna `id_pozo` y `pozo_ficticio` (POZO-00001...) a los pozos que aún no lo tienen. Regresa (tabla, pozos nuevos)."""
    tabla, nuevos = _asignar(pd.Series(identificadores).astype("int64").astype(str), F_POZOS, "Identificador", "pozo_ficticio", "POZO", 5, extra={"id_pozo": id_pozo})
    assert tabla["id_pozo"].is_unique, "Dos pozos comparten id_pozo: hay que alargar el hash"
    return tabla, nuevos


def _mapas():
    if not _cache:
        c = pd.read_csv(F_CAMPOS, dtype=str, encoding="utf-8-sig")
        p = pd.read_csv(F_POZOS, dtype=str, encoding="utf-8-sig")
        _cache["campo"] = c.set_index("campo_id")["campo_ficticio"]
        _cache["pozo"] = p.set_index("Identificador")["pozo_ficticio"]
        _cache["id_pozo"] = p.set_index("Identificador")["id_pozo"]
    return _cache


def seudonimizar(df, col_pozo="Identificador", col_campo="campo_id", quitar=COLUMNAS_SENSIBLES):
    """Cambia el pozo y el campo de una tabla por sus nombres ficticios y quita las columnas de `quitar`; todo lo que usa el tablero pasa por aquí."""
    #agrega id_pozo y pozo (ficticio) desde col_pozo, y campo (ficticio) desde col_campo
    #si truena por pozos o campos sin nombre ficticio, primero hay que correr actualizar_pozos / actualizar_campos
    m = _mapas()
    out = df.copy()
    nuevas = {}
    if col_pozo in out:
        llave = out[col_pozo].astype("int64").astype(str)
        nuevas["id_pozo"], nuevas["pozo"] = llave.map(m["id_pozo"]), llave.map(m["pozo"])
        assert nuevas["pozo"].notnull().all(), "Hay pozos sin nombre ficticio"
    if col_campo in out:
        nuevas["campo"] = out[col_campo].map(m["campo"])
        assert nuevas["campo"].notnull().sum() == out[col_campo].notnull().sum(), "Hay campos sin nombre ficticio"
        nuevas["campo"] = nuevas["campo"].fillna("Sin campo")
    out = out.drop(columns=[c for c in quitar if c in out.columns])
    for nombre, valores in reversed(list(nuevas.items())):
        out.insert(0, nombre, valores.to_numpy())
    return out


def verificar(df, nombres_reales=None):
    """Comprueba que una tabla ya no trae columnas sensibles ni nombres reales. Regresa True o lanza un error."""
    sensibles = [c for c in COLUMNAS_SENSIBLES if c in df.columns and c != "campo"]
    assert not sensibles, f"Columnas sensibles en la tabla: {sensibles}"
    if "campo" in df:
        assert df["campo"].astype(str).str.match(r"^(CAMPO-\d{4}|Sin campo)$").all(), "La columna campo trae valores que no son ficticios"
    if "pozo" in df:
        assert df["pozo"].astype(str).str.match(r"^POZO-\d{5}$").all(), "La columna pozo trae valores que no son ficticios"
    if nombres_reales is not None:
        texto = df.select_dtypes(include=["object", "string"]).astype(str)
        reales = {str(n).upper() for n in nombres_reales if isinstance(n, str) and len(n) >= 4}
        for c in texto.columns:
            encontrados = set(texto[c].str.upper().unique()) & reales
            assert not encontrados, f"Nombres reales en la columna {c}: {sorted(encontrados)[:5]}"
    return True


# ---- PARA MOSTRAR EN LOS NOTEBOOKS ----
#columnas que traen el nombre de un pozo o de un campo en alguna de las fuentes: al mostrar una tabla se quitan
NOMBRES_POZO = ["nombre", "nombre_norm", "Nombre_del_pozo", "nombre_pozo", "pozo_inv", "pozo_norm"]
NOMBRES_CAMPO = ["campo", "campo_norm", "nombre_canonico", "llave_alfanumerica", "CAMPO_OFICIAL", "CAMPO_SIH", "nombre_campo", "Campo", "asignacion", "Asignación_o_Contrato", "denominacion", "detalle_cruce"]
COORDENADAS = ["latitud", "longitud", "geometry", "x", "y"]


def pozo_ficticio(identificadores):
    """Cambia una serie (o índice) de Identificador por su nombre ficticio (POZO-00001...)."""
    s = pd.Series(identificadores)
    return s.map(lambda v: _mapas()["pozo"].get(str(int(v)), "POZO-?????") if pd.notnull(v) else v)


def campo_ficticio(campo_ids):
    """Cambia una serie (o índice) de campo_id por su nombre ficticio (CAMPO-0001...); los vacíos quedan como «Sin campo»."""
    s = pd.Series(campo_ids)
    return s.map(lambda v: _mapas()["campo"].get(v, "CAMPO-????") if pd.notnull(v) else "Sin campo")


def ficticio(df, quitar=()):
    """Copia de una tabla lista para MOSTRAR: pozo y campo con nombre ficticio, sin identificadores, nombres reales ni coordenadas."""
    #no cambia los datos: se usa solo en la última línea de una celda (head, sample, tablas de resumen)
    out = df.reset_index() if (set(df.index.names) & {"Identificador", "campo_id"}) else df.copy()
    nuevas = {}
    if "Identificador" in out:
        nuevas["pozo"] = pozo_ficticio(out["Identificador"]).to_numpy()
    if "campo_id" in out:
        nuevas["campo"] = campo_ficticio(out["campo_id"]).to_numpy()
    fuera = ["Identificador", "campo_id"] + NOMBRES_POZO + NOMBRES_CAMPO + COORDENADAS + list(quitar)
    out = out.drop(columns=[c for c in fuera if c in out.columns])
    for nombre, valores in reversed(list(nuevas.items())):
        out.insert(0, nombre, valores)
    return out
