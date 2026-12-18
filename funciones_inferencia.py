from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

# En un .py, la carpeta del script es la carpeta del proyecto.
# En un notebook, se toma como referencia el directorio actual.
try:
    CARPETA = Path(__file__).resolve().parent
except NameError:
    CARPETA = Path.cwd()

DATOS = CARPETA / "datos"
RESULTADOS = CARPETA / "resultados"
RESULTADOS.mkdir(parents=True, exist_ok=True)

ARCHIVO_MEDICOS = DATOS / "medicos.csv"
ARCHIVO_MARCAS = DATOS / "marcas.csv"
ARCHIVO_VISITAS = DATOS / "visitas.csv"
ARCHIVO_RECETAS = DATOS / "recetas.csv.gz"

SEMILLA = 123
B_BOOTSTRAP = 2000
FACTOR_MERCADO_MIN = 4
FACTOR_MERCADO_MAX = 5

MESES_PRE = range(1, 9)       # 1 a 8
MESES_POST = range(24, 33)    # 24 a 32
MESES_RANKING = range(21, 33) # 21 a 32

# ------------------------------------------------------------
# 0. CONFIGURACIÓN
# ------------------------------------------------------------

# En un .py, la carpeta del script es la carpeta del proyecto.
# En un notebook, se toma como referencia el directorio actual.
try:
    CARPETA = Path(__file__).resolve().parent
except NameError:
    CARPETA = Path.cwd()

DATOS = CARPETA / "datos"
RESULTADOS = CARPETA / "resultados"
RESULTADOS.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. FUNCIONES AUXILIARES
# ------------------------------------------------------------

def normalizar_texto(valor):
    """Normaliza texto: minúsculas, sin tildes y sin espacios extremos."""
    if pd.isna(valor):
        return ""
    texto = str(valor).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def normalizar_id(serie):
    """Evita diferencias entre identificadores numéricos y de texto."""
    return (
        serie.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def exigir_columnas(base, columnas, nombre):
    faltantes = [c for c in columnas if c not in base.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en {nombre}: {faltantes}")


def guardar_csv(base, nombre):
    ruta = RESULTADOS / nombre
    base.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"Guardado: {ruta}")
    return ruta


def share_periodo(datos, numerador, inicio, fin):
    """Share agregado por médico en un período; se expresa entre 0 y 1."""
    d = datos[datos["mes"].between(inicio, fin)]
    totales = d.groupby("id_medico")["recetas"].sum()
    numeradores = (
        d.loc[d[numerador], :]
        .groupby("id_medico")["recetas"].sum()
    )
    tabla = pd.concat(
        [totales.rename("total"), numeradores.rename("numerador")],
        axis=1
    ).fillna({"numerador": 0})
    tabla["share"] = np.where(
        tabla["total"] > 0, tabla["numerador"] / tabla["total"], np.nan
    )
    return tabla[["share"]].reset_index()


def calcular_did_estratos(base, variable_cambio="cambio"):
    """
    DiD por estratos, ponderada por cantidad de tratados de cada estrato.
    Devuelve la estimación, la tabla de estratos y la base incluida.
    """
    filas = []
    for estrato, g in base.groupby("estrato", observed=True):
        t = g.loc[g["grupo"] == "Tratado", variable_cambio].dropna()
        c = g.loc[g["grupo"] == "Control", variable_cambio].dropna()
        if len(t) and len(c):
            filas.append({
                "estrato": estrato,
                "n_tratados": len(t),
                "n_controles": len(c),
                "cambio_tratados": t.mean(),
                "cambio_controles": c.mean(),
                "did": t.mean() - c.mean()
            })
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        raise ValueError("No se encontraron estratos con tratados y controles.")
    estimacion = np.average(tabla["did"], weights=tabla["n_tratados"])
    estratos_validos = tabla["estrato"].tolist()
    incluida = base[base["estrato"].isin(estratos_validos)].copy()
    return estimacion, tabla, incluida


def bootstrap_did_estratos(base, variable_cambio="cambio",
                           repeticiones=B_BOOTSTRAP, semilla=SEMILLA):
    """
    Bootstrap por médico dentro de cada grupo y estrato.
    La ponderación se mantiene según el número original de tratados
    de cada estrato, para estimar la misma cantidad que la DiD principal.
    """
    _, tabla, incluida = calcular_did_estratos(base, variable_cambio)
    rng = np.random.default_rng(semilla)
    grupos = []
    for estrato in tabla["estrato"]:
        g = incluida[incluida["estrato"] == estrato]
        t = g.loc[g["grupo"] == "Tratado", variable_cambio].dropna().to_numpy()
        c = g.loc[g["grupo"] == "Control", variable_cambio].dropna().to_numpy()
        grupos.append((t, c, len(t)))

    estimaciones = []
    for _ in range(repeticiones):
        efectos, pesos = [], []
        for t, c, peso in grupos:
            mt = rng.choice(t, size=len(t), replace=True)
            mc = rng.choice(c, size=len(c), replace=True)
            efectos.append(mt.mean() - mc.mean())
            pesos.append(peso)
        estimaciones.append(np.average(efectos, weights=pesos))

    return (
        float(np.percentile(estimaciones, 2.5)),
        float(np.percentile(estimaciones, 97.5)),
        np.asarray(estimaciones)
    )


def construir_estratos(base):
    """Construye estratos de matrícula y quintil de volumen pretratamiento."""
    d = base.copy()
    d["quintil_matricula"] = (
        d["quintil_matricula"].astype("string").str.strip()
        .replace("", pd.NA).fillna("Sin matrícula nacional")
    )
    # Rank evita fallas de qcut cuando existen muchos empates.
    rangos = d["recetas_pre"].rank(method="first")
    d["quintil_volumen"] = pd.qcut(
        rangos, q=5, labels=["V1", "V2", "V3", "V4", "V5"]
    ).astype(str)
    d["estrato"] = (
        d["quintil_matricula"].astype(str) + "_" + d["quintil_volumen"]
    )
    return d

def agregar_share_individual(panel_datos, inicio, fin, columna, nombre):
    p = panel_datos[panel_datos["mes"].between(inicio, fin)]
    numerador = p.groupby("id_medico")[columna].sum()
    denominador = p.groupby("id_medico")["recetas_totales"].sum()
    return (numerador / denominador.replace(0, np.nan)).rename(nombre)

# Comparación descriptiva: misma muestra completa 011/000 con ambos períodos.
def share_ponderado(datos, meses_inicio, meses_fin):
    d = datos[datos["mes"].between(meses_inicio, meses_fin)]
    den = d["recetas_totales"].sum()
    return d["recetas_A_promocionadas"].sum() / den if den else np.nan

def placebo_did(recetas, base_placebo, columna_indicadora, pre_ini, pre_fin, post_ini, post_fin, nombre, semilla):
    pre = share_periodo(recetas, columna_indicadora, pre_ini, pre_fin).rename(columns={"share": "pre"})
    post = share_periodo(recetas, columna_indicadora, post_ini, post_fin).rename(columns={"share": "post"})
    b = base_placebo.merge(pre, on="id_medico", how="left").merge(post, on="id_medico", how="left")
    b = b.dropna(subset=["pre", "post"]).copy()
    b["cambio"] = b["post"] - b["pre"]
    b = construir_estratos(b)
    efecto, tabla, incluida = calcular_did_estratos(b)
    li, ls, _ = bootstrap_did_estratos(b, repeticiones=B_BOOTSTRAP, semilla=semilla)
    return {
        "prueba": nombre, "did_ajustada_pp": efecto * 100,
        "ic95_inferior_pp": li * 100, "ic95_superior_pp": ls * 100,
        "n_tratados": (incluida["grupo"] == "Tratado").sum(),
        "n_controles": (incluida["grupo"] == "Control").sum(),
        "estratos": len(tabla)
    }

def coef_wls(X, y, pesos):
    Xn = X.astype(float).to_numpy()
    yn = np.asarray(y, dtype=float)
    w = np.asarray(pesos, dtype=float)
    beta = np.linalg.lstsq(Xn * w[:, None], yn * w, rcond=None)[0]
    return beta