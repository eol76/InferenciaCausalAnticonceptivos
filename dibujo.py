"""Funciones de dibujo de la clase 3 de inferencia causal (UTN, MCDUTN 2026).

Las usan todos los notebooks de esta carpeta. Para importarlas, este archivo tiene que estar
en la misma carpeta que el notebook (en Colab: subirlo junto con el notebook).

    from dibujo import grafo, mostrar, dibujar_grafo, dibujar_nube, nube_franja

Variables: A = ansiedad, I = insomnio, R = bajo rendimiento en el trabajo.
Paso 8 (viajes compartidos): B = bolsillo ajustado, C = autoriza compartir, V = viaje compartido, P = propina.
Paso 9: Z = ruido nocturno. Paso 10: M = días de licencia.
Paso 11 (descubrimiento con gCastle): grafos de nodos numerados en círculo y mapas de calor de matrices de adyacencia.
Paso 12 (capacitación laboral): grafo con las variables ordenadas por el tiempo.
Paso 13 (diferencia en diferencias): N = turno noche, S = programa de sueño; curvas mes a mes.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# --- Estilo -----------------------------------------------------------------

_instaladas = {f.name for f in font_manager.fontManager.ttflist}
LETRA = next(f for f in ["IBM Plex Sans", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]
             if f in _instaladas or f == "DejaVu Sans")

TINTA = "#1B2A3A"     # texto y flechas
GRIS = "#8A94A0"
FONDO = "#FAF8F3"
GRILLA = "#E9E4D6"
APAGADO = "#DDD7CA"   # puntos que quedan afuera de una franja
CORTADA = "#C9C2B4"   # flechas que corta una intervención
COLOR = {"A": "#6A4C93", "I": "#1F5FA0", "R": "#C2610F",   # ansiedad violeta, insomnio azul, rendimiento naranja
         "B": "#7A6A55", "C": "#2E7D5B", "V": "#1F8A8A", "P": "#B03A48",   # paso 8
         "Z": "#8C6D1F",                                                  # paso 9
         "M": "#4F6B3A"}                                                  # paso 10
NOMBRE = {"A": "ansiedad", "I": "insomnio", "R": "bajo rendimiento",
          "B": "bolsillo ajustado", "C": "autoriza compartir", "V": "viaje compartido", "P": "propina",
          "Z": "ruido nocturno", "M": "días de licencia"}
GENERO = {"A": "a", "I": "o", "R": "o", "B": "o", "C": "o", "V": "o", "P": "a", "Z": "o", "M": "o"}   # fijada / fijado
ESCALA_A = LinearSegmentedColormap.from_list("ansiedad", ["#D99A0E", "#E4DCCB", "#4B2A82"])   # poca · media · mucha

plt.rcParams.update({
    "font.family": LETRA,
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.edgecolor": GRIS, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": GRIS, "ytick.color": GRIS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "semibold", "axes.titlesize": 14, "axes.labelsize": 12,
    "figure.dpi": 110,
})


def escala(v):
    """Escala de colores para pintar puntos según la variable v (poca → mucha)."""
    if v == "A":
        return ESCALA_A
    return LinearSegmentedColormap.from_list(v, ["#D99A0E", "#E4DCCB", COLOR[v]])


def rotulo(v):
    """«I · insomnio», para los ejes."""
    return f"{v} · {NOMBRE[v]}"


# --- Grafos -----------------------------------------------------------------

# Cada disposición dice dónde va cada nodo, dónde su ruido y de qué lado su nombre.
DISPOSICIONES = {
    # A arriba al medio; I y R abajo (causa común, y los pasos 1 a 3)
    "triangulo": dict(
        pos={"A": (0.5, 0.75), "I": (0.0, 0.0), "R": (1.0, 0.0)},
        posu={"A": (0.5, 1.38), "I": (-0.62, 0.0), "R": (1.62, 0.0)},
        lado={"A": "derecha", "I": "abajo", "R": "abajo"},
        xlim=(-0.85, 1.85), ylim=(-0.42, 1.53)),
    # A → I → R en fila (cadena)
    "fila": dict(
        pos={"A": (0.0, 0.0), "I": (1.35, 0.0), "R": (2.7, 0.0)},
        posu={"A": (0.0, 0.62), "I": (1.35, 0.62), "R": (2.7, 0.62)},
        lado={"A": "abajo", "I": "abajo", "R": "abajo"},
        xlim=(-0.6, 3.3), ylim=(-0.42, 0.8)),
    # A y I arriba, R abajo al medio (colisionador)
    "colisionador": dict(
        pos={"A": (0.0, 0.75), "I": (1.0, 0.75), "R": (0.5, 0.0)},
        posu={"A": (-0.62, 0.75), "I": (1.62, 0.75), "R": (0.5, -0.62)},
        lado={"A": "arriba", "I": "arriba", "R": "derecha"},
        xlim=(-0.85, 1.85), ylim=(-0.8, 1.22)),
    # C → V → P en fila, con B arriba empujando a C y a P (puerta delantera, paso 8)
    "delantera": dict(
        pos={"B": (1.35, 1.15), "C": (0.0, 0.0), "V": (1.35, 0.0), "P": (2.7, 0.0)},
        posu={"B": (1.97, 1.15), "C": (-0.62, 0.0), "V": (0.9, 0.5), "P": (3.32, 0.0)},
        lado={"B": "arriba", "C": "abajo", "V": "abajo", "P": "abajo"},
        xlim=(-0.85, 3.55), ylim=(-0.42, 1.6)),
    # Z → I → R en fila, con A arriba empujando a I y a R (variable instrumental, paso 9)
    "instrumento": dict(
        pos={"A": (2.025, 1.0), "Z": (0.0, 0.0), "I": (1.35, 0.0), "R": (2.7, 0.0)},
        posu={"A": (2.645, 1.0), "Z": (-0.62, 0.0), "I": (1.0, 0.72), "R": (3.32, 0.0)},
        lado={"A": "arriba", "Z": "abajo", "I": "abajo", "R": "abajo"},
        xlim=(-0.85, 3.55), ylim=(-0.42, 1.45)),
    # Z → I → R en fila, A arriba (causa común) y M abajo (colisionador de I y R): paso 10
    "cuatro_fases": dict(
        pos={"A": (0.675, 0.95), "Z": (-1.35, 0.0), "I": (0.0, 0.0), "R": (1.35, 0.0), "M": (0.675, -0.95)},
        posu={"A": (1.295, 0.95), "Z": (-1.97, 0.0), "I": (-0.45, -0.55), "R": (1.97, 0.0), "M": (1.295, -0.95)},
        lado={"A": "arriba", "Z": "abajo", "I": "arriba-izq", "R": "arriba-der", "M": "abajo"},
        xlim=(-2.2, 2.4), ylim=(-1.42, 1.38)),
}
RAD, RAD_U = 0.17, 0.11


def _flecha(ax, p0, p1, r0, r1, color, lw, ls="-"):
    """Flecha de borde a borde entre dos círculos."""
    (x0, y0), (x1, y1) = p0, p1
    d = np.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    ax.add_patch(FancyArrowPatch((x0 + (r0 + 0.03) * ux, y0 + (r0 + 0.03) * uy),
                                 (x1 - (r1 + 0.03) * ux, y1 - (r1 + 0.03) * uy),
                                 arrowstyle=f"-|>,head_length={lw * 3.8:.1f},head_width={lw * 2.3:.1f}",
                                 shrinkA=0, shrinkB=0, lw=lw, ls=ls, color=color, zorder=1))


def dibujar_grafo(ax, nodos, flechas=(), titulo=None, fijos=(), intervenidos=(), ocultos=(),
                  disposicion="triangulo"):
    """Dibuja un grafo en `ax`.

    nodos:        las variables, p. ej. ["I", "R"] o ["A", "I", "R"]
    flechas:      pares (desde, hacia), p. ej. [("A", "I"), ("A", "R")]
    fijos:        variables fijadas (se eligen filas): el nodo va pintado de lleno
    intervenidos: variables intervenidas (se cambia su regla): nodo cuadrado y lleno, sin ruido;
                  las flechas que le entraban quedan cortadas (punteadas y claras)
    ocultos:      variables que no están en la planilla: nodo punteado y gris
    disposicion:  "triangulo", "fila", "colisionador", "delantera", "instrumento" o "cuatro_fases"
    """
    d = DISPOSICIONES[disposicion]
    pos, posu, lado = d["pos"], d["posu"], d["lado"]
    for v in nodos:
        pu, (x, y) = posu[v], pos[v]
        intervenido = v in intervenidos
        lleno = intervenido or v in fijos
        if not intervenido:                       # al intervenir, la regla ya no usa el ruido
            ax.add_patch(Circle(pu, RAD_U, facecolor=FONDO, edgecolor=GRIS, lw=1.6, ls=(0, (3, 2)), zorder=2))
            ax.text(*pu, f"$U_{v}$", ha="center", va="center", fontsize=15, color=GRIS, zorder=3)
            _flecha(ax, pu, (x, y), RAD_U, RAD, GRIS, 1.6)
        if intervenido:
            ax.add_patch(FancyBboxPatch((x - RAD * 0.88, y - RAD * 0.88), 2 * RAD * 0.88, 2 * RAD * 0.88,
                                        boxstyle="round,pad=0,rounding_size=0.05",
                                        facecolor=COLOR[v], edgecolor=TINTA, lw=3, zorder=2))
        elif v in ocultos:
            ax.add_patch(Circle((x, y), RAD, facecolor=FONDO, edgecolor=GRIS, lw=2.4, ls=(0, (4, 3)), zorder=2))
        else:
            ax.add_patch(Circle((x, y), RAD, facecolor=COLOR[v] if lleno else "white",
                                edgecolor=COLOR[v], lw=3, zorder=2))
        ax.text(x, y + 0.01, v, ha="center", va="center", fontsize=26, fontweight="bold",
                color="white" if lleno else GRIS if v in ocultos else COLOR[v], zorder=3)
        sufijo = (" · intervenid" + GENERO[v]) if intervenido else (" · fijad" + GENERO[v]) if v in fijos             else (" · no medid" + GENERO[v]) if v in ocultos else ""
        estilo = dict(fontsize=12, color=COLOR[v] if lleno else GRIS,
                      fontweight="semibold" if lleno else "normal")
        if lado[v] == "arriba-izq":
            ax.text(x - 0.08, y + RAD + 0.05, NOMBRE[v] + sufijo, ha="right", va="bottom", **estilo)
        elif lado[v] == "arriba-der":
            ax.text(x + 0.08, y + RAD + 0.05, NOMBRE[v] + sufijo, ha="left", va="bottom", **estilo)
        elif lado[v] == "derecha":
            ax.text(x + RAD + 0.08, y, NOMBRE[v] + sufijo, ha="left", va="center", **estilo)
        elif lado[v] == "arriba":
            ax.text(x, y + RAD + 0.07, NOMBRE[v] + sufijo, ha="center", va="bottom", **estilo)
        else:
            ax.text(x, y - RAD - 0.07, NOMBRE[v] + sufijo, ha="center", va="top", **estilo)
    for desde, hacia in flechas:
        if hacia in intervenidos:
            _flecha(ax, pos[desde], pos[hacia], RAD, RAD, CORTADA, 2.2, ls=(0, (4, 3)))
        else:
            _flecha(ax, pos[desde], pos[hacia], RAD, RAD, TINTA, 2.6)
    ax.set_xlim(*d["xlim"])
    ylim = d["ylim"]
    if disposicion == "triangulo" and "A" not in nodos:
        ylim = (ylim[0], 0.3)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo, pad=6)


def grafo(nodos, flechas=(), titulo=None, fijos=(), intervenidos=(), ocultos=(), disposicion="triangulo"):
    """El grafo solo, en una figura propia."""
    d = DISPOSICIONES[disposicion]
    ancho = d["xlim"][1] - d["xlim"][0]
    alto = d["ylim"][1] - d["ylim"][0]
    if disposicion == "triangulo" and "A" not in nodos:
        alto = 0.72
    fig, ax = plt.subplots(figsize=(6, max(1.9, 6 * alto / ancho + 0.5)))
    dibujar_grafo(ax, nodos, flechas, fijos=fijos, intervenidos=intervenidos, ocultos=ocultos,
                  disposicion=disposicion)
    if titulo:
        fig.suptitle(titulo, fontsize=15, fontweight="semibold", x=0.04, ha="left")
    fig.tight_layout()
    plt.show()


# --- Nubes de puntos ----------------------------------------------------------

def caja_r(ax, corr):
    """El recuadro con la correlación, arriba a la izquierda."""
    ax.text(0.04, 0.95, f"r = {corr:+.2f}".replace(".", ","), transform=ax.transAxes,
            ha="left", va="top", fontsize=14, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRILLA))


def ejes_nube(ax, etiquetas=True, vx="I", vy="R"):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    if etiquetas:
        ax.set_xlabel(rotulo(vx), color=COLOR[vx], fontweight="semibold")
        ax.set_ylabel(rotulo(vy), color=COLOR[vy], fontweight="semibold")
    ax.grid(color=GRILLA, lw=0.8)
    ax.set_axisbelow(True)


def dibujar_nube(ax, x, y, color_z=None, titulo=None, vx="I", vy="R", vz="A"):
    """Nube de vx contra vy (por defecto, I contra R). color_z: valores de vz para pintar cada punto."""
    if color_z is None:
        ax.scatter(x, y, s=9, alpha=0.35, color=TINTA, edgecolors="none")
    else:
        orden = np.argsort(color_z)                     # los valores altos, arriba
        ax.scatter(x[orden], y[orden], s=12, alpha=0.9, c=color_z[orden], cmap=escala(vz),
                   vmin=10, vmax=90, edgecolors="none")
    ejes_nube(ax, True, vx, vy)
    caja_r(ax, np.corrcoef(x, y)[0, 1])
    if titulo:
        ax.set_title(titulo, pad=10)


def nube_franja(ax, x, y, z, desde, hasta, etiquetas=True, titulo=True, vx="I", vy="R", vz="A"):
    """Toda la nube apagada y, encima, los que tienen vz entre `desde` y `hasta`, del color de vz."""
    en_franja = (z >= desde) & (z < hasta)
    ax.scatter(x, y, s=7, color=APAGADO, edgecolors="none")
    ax.scatter(x[en_franja], y[en_franja], s=14, color=COLOR[vz], edgecolors=TINTA, linewidths=0.3)
    ejes_nube(ax, etiquetas, vx, vy)
    caja_r(ax, np.corrcoef(x[en_franja], y[en_franja])[0, 1])
    if titulo is True:
        titulo = f"{vz} entre {desde} y {hasta}"
    if titulo:
        ax.set_title(f"{titulo}  ·  {en_franja.sum()} empleados", fontsize=12, pad=8)


def barra(fig, ax, vz="A"):
    """Referencia de colores para la variable vz, al lado de una nube."""
    sm = plt.cm.ScalarMappable(cmap=escala(vz), norm=plt.Normalize(10, 90))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03, ticks=[10, 50, 90])
    cb.set_label(rotulo(vz), color=COLOR[vz], fontweight="semibold")
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=GRIS, labelcolor=GRIS)


def barra_ansiedad(fig, ax):
    barra(fig, ax, "A")


def cinco_franjas(x, y, z, franjas, titulo=None, vx="I", vy="R", vz="A"):
    """Una nube por franja de vz, una al lado de la otra."""
    fig, ejes = plt.subplots(1, len(franjas), figsize=(3.2 * len(franjas), 4), sharey=True)
    for ax, (desde, hasta) in zip(ejes, franjas):
        nube_franja(ax, x, y, z, desde, hasta, etiquetas=False, vx=vx, vy=vy, vz=vz)
        ax.set_xlabel(rotulo(vx), color=COLOR[vx], fontweight="semibold")
    ejes[0].set_ylabel(rotulo(vy), color=COLOR[vy], fontweight="semibold")
    if titulo:
        fig.suptitle(titulo, fontsize=16, fontweight="semibold", x=0.04, ha="left")
    fig.tight_layout()
    plt.show()


# --- Histogramas ---------------------------------------------------------------

def dibujar_histogramas(ax, series, v="R", titulo=None):
    """Histogramas superpuestos de la variable v.

    series: lista de (valores, etiqueta, color, relleno). Cada serie marca su promedio con una línea.
    """
    bordes = np.arange(0, 102, 4)
    for k, (valores, etiqueta, color, relleno) in enumerate(series):
        prom = np.mean(valores)
        if relleno:
            ax.hist(valores, bins=bordes, density=True, color=color, alpha=0.55, edgecolor="none")
        else:
            ax.hist(valores, bins=bordes, density=True, histtype="step", color=color, lw=2.4)
        ax.axvline(prom, color=color, lw=2, ls=(0, (4, 2)))
        ax.text(0.98, 0.95 - 0.12 * k, f"{etiqueta}: promedio {prom:.0f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=11.5, color=color, fontweight="semibold")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(rotulo(v), color=COLOR[v], fontweight="semibold")
    ax.grid(axis="x", color=GRILLA, lw=0.8)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, pad=10)


# --- Comparar métodos contra la vara ---------------------------------------------

def dibujar_comparacion(metodos, hacer, etiqueta_x, xlim, decimales=1):
    """Un punto por método y una línea punteada en el valor de hacer (la vara).

    metodos: lista de (nombre, valor, color).
    """
    fmt = lambda v: f"{v:.{decimales}f}".replace(".", ",")
    corrida = 0.015 * (xlim[1] - xlim[0])
    n = len(metodos)
    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.75 * n))
    ax.axvline(hacer, color=TINTA, lw=2, ls=(0, (4, 2)))
    ax.text(hacer, -0.6, f"  hacer: {fmt(hacer)}", color=TINTA, fontweight="semibold", va="center")
    for k, (nombre, v, c) in enumerate(metodos):
        ax.plot([hacer, v], [k, k], color=GRILLA, lw=3, zorder=1)
        ax.scatter([v], [k], s=160, color=c, zorder=2, edgecolors="white", linewidths=1.5)
        a_la_izq = v < hacer                      # la etiqueta, del lado opuesto a la línea de hacer
        ax.text(v - corrida if a_la_izq else v + corrida, k + 0.22, fmt(v), color=c, fontweight="bold",
                fontsize=12, ha="right" if a_la_izq else "left")
    ax.set_yticks(range(n))
    ax.set_yticklabels([m[0] for m in metodos], fontsize=12)
    ax.set_ylim(-0.85, n - 0.4)
    ax.set_xlim(*xlim)
    ax.set_xlabel(etiqueta_x)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRILLA)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()


# --- Grafo y nube juntos -------------------------------------------------------

def mostrar(x, y, nodos, flechas=(), titulo=None, color_a=None, fijos=(), vx="I", vy="R", vz="A",
            disposicion="triangulo"):
    """A la izquierda el grafo; a la derecha la nube de vx contra vy (por defecto, I contra R)."""
    fig, (g, n) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    dibujar_grafo(g, nodos, flechas, fijos=fijos, disposicion=disposicion)
    dibujar_nube(n, x, y, color_a, vx=vx, vy=vy, vz=vz)
    if color_a is not None:
        barra(fig, n, vz)
    if titulo:
        fig.suptitle(titulo, fontsize=16, fontweight="semibold", x=0.06, ha="left")
    fig.tight_layout()
    plt.show()


# --- Descubrimiento causal (paso 11) -------------------------------------------
# Grafos de nodos numerados en círculo, como los que arma gCastle, y matrices de adyacencia como mapas de calor.
# Convención de gCastle: matriz[i, j] = 1 quiere decir i → j (fila = de dónde sale, columna = a dónde llega).

ACIERTA, SOBRA, FALTA, SIN_DIR = "#2E7D5B", "#B03A48", "#A7AFB8", "#1F8A8A"


def clasificar(est, ver):
    """Compara la matriz estimada con la verdadera, arista por arista.

    Devuelve un dict con listas de pares (i, j):
      acierta: está en las dos, con la misma dirección
      al_reves: está en la verdadera como j → i y en la estimada como i → j
      sin_dir: la estimada tiene 1 en [i, j] y en [j, i] (no decidió la dirección); se guarda con la dirección verdadera
      falta:   está en la verdadera y no en la estimada
      sobra:   está en la estimada y no en la verdadera
    """
    est, ver = np.asarray(est), np.asarray(ver)
    d = len(ver)
    c = {k: [] for k in ("acierta", "al_reves", "sin_dir", "falta", "sobra")}
    for i in range(d):
        for j in range(d):
            if ver[i, j]:
                if est[i, j] and est[j, i]:
                    c["sin_dir"].append((i, j))
                elif est[i, j]:
                    c["acierta"].append((i, j))
                elif est[j, i]:
                    c["al_reves"].append((j, i))
                else:
                    c["falta"].append((i, j))
            elif est[i, j] and not ver[j, i] and not (est[j, i] and j < i):
                c["sobra"].append((i, j))
    return c


def _pos_circulo(d, radio=1.0):
    ang = np.radians(90 - 360 * np.arange(d) / d)          # el 0 arriba, en el sentido del reloj
    return [(radio * np.cos(a), radio * np.sin(a)) for a in ang]


def dibujar_circulo(ax, matriz, ver=None, titulo=None, resaltar=None, radio_nodo=0.13):
    """Dibuja una matriz de adyacencia como grafo con los nodos en círculo.

    ver:      si se pasa la matriz verdadera, cada flecha se pinta según si acierta, sobra o falta
    resaltar: un nodo cuyas flechas salientes se pintan de rojo (para leer una fila de la matriz)
    """
    m = np.asarray(matriz)
    d = len(m)
    pos = _pos_circulo(d)
    if ver is None:
        for i in range(d):
            for j in range(d):
                if m[i, j]:
                    color = SOBRA if resaltar == i else TINTA
                    _flecha(ax, pos[i], pos[j], radio_nodo, radio_nodo, color, 2.6 if resaltar == i else 1.7)
    else:
        c = clasificar(m, ver)
        for i, j in c["acierta"]:
            _flecha(ax, pos[i], pos[j], radio_nodo, radio_nodo, ACIERTA, 2.4)
        for i, j in c["sobra"] + c["al_reves"]:
            _flecha(ax, pos[i], pos[j], radio_nodo, radio_nodo, SOBRA, 2.4)
        for i, j in c["falta"]:
            _flecha(ax, pos[i], pos[j], radio_nodo, radio_nodo, FALTA, 2.0, ls=(0, (4, 3)))
        for i, j in c["sin_dir"]:
            (x0, y0), (x1, y1) = pos[i], pos[j]
            ax.plot([x0, x1], [y0, y1], color=SIN_DIR, lw=3, zorder=1, solid_capstyle="butt")
        conteo = [(ACIERTA, "-", len(c["acierta"]), "aciertan"), (SOBRA, "-", len(c["sobra"]) + len(c["al_reves"]), "sobran o al revés"),
                  (FALTA, "--", len(c["falta"]), "faltan"), (SIN_DIR, "-", len(c["sin_dir"]), "sin dirección")]
        for k, (col, ls, n, t) in enumerate(conteo):
            ax.plot([1.45, 1.65], [0.55 - 0.32 * k] * 2, color=col, lw=3, ls=ls)
            ax.text(1.72, 0.55 - 0.32 * k, f"{n}  {t}", va="center", fontsize=12, color=TINTA)
    for k, (x, y) in enumerate(pos):
        ax.add_patch(Circle((x, y), radio_nodo, facecolor="white", edgecolor=TINTA, lw=2, zorder=2))
        ax.text(x, y, str(k), ha="center", va="center", fontsize=14, fontweight="bold", color=TINTA, zorder=3)
    ax.set_xlim(-1.25, 2.9 if ver is not None else 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo, pad=6, loc="left")


def circulo(matriz, ver=None, titulo=None, resaltar=None):
    """El grafo en círculo, en una figura propia."""
    fig, ax = plt.subplots(figsize=(8.2 if ver is not None else 5.2, 5.2))
    dibujar_circulo(ax, matriz, ver=ver, titulo=titulo, resaltar=resaltar)
    fig.tight_layout()
    plt.show()


def _dibujar_matriz(ax, colores, valores, titulo):
    d = len(valores)
    for i in range(d):
        for j in range(d):
            ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, facecolor=colores[i][j], edgecolor="none"))
            if valores[i][j]:
                ax.text(j + 0.5, i + 0.5, "1", ha="center", va="center", fontsize=9, color="white")
    ax.set_xlim(0, d)
    ax.set_ylim(d, 0)
    ax.set_xticks(np.arange(d) + 0.5, range(d))
    ax.set_yticks(np.arange(d) + 0.5, range(d))
    ax.tick_params(length=0, labelsize=10)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")
    ax.set_title(titulo, pad=24, loc="left")


def mapas_de_calor(est, ver, juntas=True):
    """Las dos matrices lado a lado (estimada y verdadera) y, si juntas=True, una tercera con las dos superpuestas:
    cada celda pintada según si la flecha está en las dos, sólo en la estimada o sólo en la verdadera."""
    est, ver = np.asarray(est), np.asarray(ver)
    d = len(ver)
    negro = lambda m: [["#1B2A3A" if m[i, j] else "white" for j in range(d)] for i in range(d)]
    paneles = [(negro(est), est, "estimada"), (negro(ver), ver, "verdadera")]
    if juntas:
        col = [["white"] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                if est[i, j] and est[j, i] and (ver[i, j] or ver[j, i]):
                    col[i][j] = SIN_DIR
                elif est[i, j] and ver[i, j]:
                    col[i][j] = ACIERTA
                elif est[i, j]:
                    col[i][j] = SOBRA
                elif ver[i, j]:
                    col[i][j] = FALTA
        paneles.append((col, ((est + ver) > 0).astype(int), "las dos juntas"))
    fig, axs = plt.subplots(1, len(paneles), figsize=(4.4 * len(paneles), 4.9))
    for ax, (c, v, t) in zip(axs, paneles):
        _dibujar_matriz(ax, c, v, t)
    if juntas:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=ACIERTA, label="en las dos"), Patch(color=SOBRA, label="sólo en la estimada"),
                            Patch(color=FALTA, label="sólo en la verdadera"), Patch(color=SIN_DIR, label="sin dirección")],
                   loc="lower center", ncol=4, frameon=False, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    plt.show()


# --- Paso 12: grafo con el orden del tiempo -----------------------------------------
# Las variables van en columnas según cuándo ocurren (de izquierda a derecha). Una flecha que va hacia atrás en el
# tiempo, o entre dos rasgos de nacimiento, es imposible y se pinta de rojo.

POS_CAPACITACION = {"edad": (0, 2), "afroamericano": (0, 1), "hispano": (0, 0),
                    "casado": (1.3, 2), "educacion": (1.3, 1), "sin_titulo": (1.3, 0),
                    "ingreso_74": (2.6, 1.6), "ingreso_75": (3.6, 0.4), "capacitado": (4.7, 1.6), "ingreso_78": (5.9, 1)}
ETIQUETA_CAPACITACION = {"edad": "edad", "afroamericano": "afro-\namericano", "hispano": "hispano", "casado": "casado",
                         "educacion": "educación", "sin_titulo": "sin título", "ingreso_74": "ingreso\n1974",
                         "ingreso_75": "ingreso\n1975", "capacitado": "capacitado", "ingreso_78": "ingreso\n1978"}
CAPA_CAPACITACION = {"edad": 0, "afroamericano": 0, "hispano": 0, "casado": 1, "educacion": 1, "sin_titulo": 1,
                     "ingreso_74": 2, "ingreso_75": 3, "capacitado": 4, "ingreso_78": 5}
CAPACITADO = "#1F5FA0"


def imposible(desde, hacia, capa=CAPA_CAPACITACION):
    """Una flecha es imposible si va hacia atrás en el tiempo o une dos rasgos de nacimiento."""
    return capa[desde] > capa[hacia] or (desde != hacia and capa[desde] == capa[hacia] == 0)


def grafo_tiempo(matriz, nombres, titulo=None, capas=True):
    """Dibuja la matriz que devuelve gCastle con las variables ordenadas por el tiempo.

    rojo: flechas imposibles · azul: flechas que llegan a «capacitado» · gris: el resto.
    capas=True dibuja las franjas de tiempo de fondo.
    """
    m = np.asarray(matriz)
    pos, et = POS_CAPACITACION, ETIQUETA_CAPACITACION
    fig, ax = plt.subplots(figsize=(11, 4.9))
    if capas:
        franjas = [(-0.6, 0.65, "de nacimiento"), (0.65, 1.95, "estudios y familia"), (1.95, 3.1, "1974"),
                   (3.1, 4.15, "1975"), (4.15, 5.3, "1976–77"), (5.3, 6.5, "1978")]
        for k, (x0, x1, t) in enumerate(franjas):
            ax.add_patch(plt.Rectangle((x0, -0.75), x1 - x0, 3.3, facecolor=GRILLA if k % 2 == 0 else FONDO,
                                       edgecolor="none", zorder=0))
            ax.text((x0 + x1) / 2, -0.68, t, ha="center", va="bottom", fontsize=10, color=GRIS)
    cajas = {}
    for v in nombres:
        x, y = pos[v]
        destacado = v in ("capacitado", "ingreso_78")
        cajas[v] = FancyBboxPatch((x - 0.5, y - 0.27), 1.0, 0.54, boxstyle="round,pad=0,rounding_size=0.12",
                                  facecolor=CAPACITADO if v == "capacitado" else "white",
                                  edgecolor=CAPACITADO if destacado else TINTA, lw=2, zorder=2)
        ax.add_patch(cajas[v])
        ax.text(x, y, et[v], ha="center", va="center", fontsize=11, linespacing=1.0,
                color="white" if v == "capacitado" else TINTA, fontweight="semibold" if destacado else "normal", zorder=3)
    n_imp = 0
    for i, a in enumerate(nombres):
        for j, b in enumerate(nombres):
            if not m[i, j]:
                continue
            doble = m[j, i]
            if doble and j < i:
                continue
            if doble:
                color, lw = GRIS, 1.6
            elif imposible(a, b):
                color, lw = "#B03A48", 2.6
                n_imp += 1
            elif b == "capacitado":
                color, lw = CAPACITADO, 2.8
            else:
                color, lw = "#9AA3AD", 1.5
            (x0, y0), (x1, y1) = pos[a], pos[b]
            curva = "arc3,rad=0.45" if abs(x0 - x1) < 0.01 else "arc3,rad=0.08"
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=curva, patchA=cajas[a], patchB=cajas[b],
                                         arrowstyle="-" if doble else "-|>,head_length=8,head_width=4.5",
                                         shrinkA=2, shrinkB=2, lw=lw, color=color, zorder=1))
    ax.set_xlim(-0.6, 6.5)
    ax.set_ylim(-0.75, 2.55)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo + (f"  ·  {n_imp} flechas imposibles" if n_imp else ""), loc="left", pad=8)
    fig.tight_layout()
    plt.show()


# --- Paso 13: diferencia en diferencias ---------------------------------------

COLOR.update({"N": "#7A6A55", "S": "#1F8A8A"})
NOMBRE.update({"N": "turno noche", "S": "programa de sueño"})
GENERO.update({"N": "o", "S": "o"})
DISPOSICIONES["did"] = dict(
    pos={"S": (2.0, 0.0), "I": (3.4, 0.0), "R": (4.8, 0.0), "A": (2.7, 1.15), "N": (3.4, -1.15)},
    posu={"S": (1.35, 0.0), "I": (3.4, 0.75), "R": (4.8, 0.75), "A": (2.05, 1.15), "N": (2.75, -1.15)},
    lado={"S": "arriba-izq", "I": "abajo", "R": "derecha", "A": "arriba", "N": "abajo"},
    xlim=(0.3, 6.6), ylim=(-1.75, 1.7))
CON_PROGRAMA, SIN_PROGRAMA = "#1F8A8A", "#8A94A0"


def dibujar_curvas(ax, meses, series, inicio=13, titulo=None, falso=None, ylim=None):
    """R promedio mes a mes. series: lista de (etiqueta, valores, color) o (etiqueta, valores, color, estilo).

    inicio: mes en que arranca el programa (línea llena). falso: mes de un programa falso (línea punteada).
    """
    ax.axvspan(inicio - 0.5, meses[-1] + 0.5, color=GRILLA, alpha=0.6, lw=0)
    ax.axvline(inicio - 0.5, color=TINTA, lw=1.4)
    ax.text(inicio - 0.3, 1.0, "arranca el programa", transform=ax.get_xaxis_transform(), va="top", fontsize=10, color=TINTA)
    if falso is not None:
        ax.axvline(falso - 0.5, color="#B03A48", lw=1.4, ls=(0, (4, 3)))
        ax.text(falso - 0.3, 1.0, "programa falso", transform=ax.get_xaxis_transform(), va="top", fontsize=10, color="#B03A48")
    for serie in series:
        etiqueta, valores, color = serie[:3]
        estilo = serie[3] if len(serie) > 3 else "-"
        ax.plot(meses, valores, color=color, lw=2.6, ls=estilo, label=etiqueta)
    ax.set_xlabel("mes")
    ax.set_ylabel(rotulo("R"))
    ax.set_xticks([1, 6, 12, 13, 18, 24])
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRILLA)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=10)
    if titulo:
        ax.set_title(titulo, loc="left")


# --- Sólo en la UNO: el sesgo del éxito (paso 5) -------------------------------
VERDE = "#2E7D5B"


def grafo_choque(izq, der, abajo, ruidos=("", ""), titulo=None):
    """Un colisionador con nombres: izq → abajo ← der. Cada causa con su ruido; la de abajo es una regla sin ruido."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    pos = {izq: (0.0, 1.0), der: (2.2, 1.0), abajo: (1.1, 0.0)}
    for nombre, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x - 0.5, y - 0.17), 1.0, 0.34, boxstyle="round,pad=0,rounding_size=0.17",
                                    facecolor="white", edgecolor=TINTA, lw=2.4, zorder=2))
        ax.text(x, y, nombre, ha="center", va="center", fontsize=15, fontweight="semibold", color=TINTA, zorder=3)
    for causa, u in zip((izq, der), ruidos):
        (x0, y0), (x1, y1) = pos[causa], pos[abajo]
        lado = 1 if x0 < x1 else -1
        ax.add_patch(FancyArrowPatch((x0 + 0.2 * lado, y0 - 0.19), (x1 - 0.32 * lado, y1 + 0.19), arrowstyle="-|>",
                                     mutation_scale=22, color=TINTA, lw=2.4, zorder=1))
        pu = (x0, y0 + 0.62)
        ax.add_patch(Circle(pu, RAD_U, facecolor=FONDO, edgecolor=GRIS, lw=1.6, ls=(0, (3, 2)), zorder=2))
        ax.text(*pu, f"$U_{u}$" if u else "$U$", ha="center", va="center", fontsize=14, color=GRIS, zorder=3)
        ax.add_patch(FancyArrowPatch((x0, y0 + 0.62 - RAD_U), (x0, y0 + 0.19), arrowstyle="-|>", mutation_scale=16,
                                     color=GRIS, lw=1.6, zorder=1))
    ax.set_xlim(-0.7, 2.9)
    ax.set_ylim(-0.3, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        fig.suptitle(titulo, fontsize=15, fontweight="semibold", x=0.04, ha="left")
    fig.tight_layout()
    plt.show()


def nube_exito(ax, x, y, elegidos=None, nx="", ny="", titulo=None, linea=None):
    """Puntajes de 0 a 10: todos apagados y, encima, los elegidos. El recuadro es la correlación entre los elegidos.
    linea: ("suma", u) dibuja x + y = u; ("ambas", u), el borde de «las dos mayores que u»."""
    if elegidos is None:
        elegidos = np.ones(len(x), bool)
        ax.scatter(x, y, s=9, alpha=0.4, color=TINTA, edgecolors="none")
    else:
        ax.scatter(x[~elegidos], y[~elegidos], s=7 if len(x) <= 2000 else 3, color=APAGADO, edgecolors="none")
        ax.scatter(x[elegidos], y[elegidos], s=14, color=VERDE, edgecolors=TINTA, linewidths=0.3)
    if linea and linea[0] == "suma":
        u = linea[1]
        ax.plot([u - 10, 10], [10, u - 10], color=TINTA, lw=1.6, ls=(0, (5, 4)))
    elif linea and linea[0] == "ambas":
        u = linea[1]
        ax.plot([u, u, 10], [10, u, u], color=TINTA, lw=1.6, ls=(0, (5, 4)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel(nx, fontweight="semibold")
    ax.set_ylabel(ny, fontweight="semibold")
    ax.grid(color=GRILLA, lw=0.8)
    ax.set_axisbelow(True)
    caja_r(ax, np.corrcoef(x[elegidos], y[elegidos])[0, 1])
    if titulo:
        ax.set_title(f"{titulo}  ·  {elegidos.sum()}", fontsize=12, pad=8)


# --- Clase 9 de la UNO: los datos de Chile (pasos 14 a 20) ---------------------
# Paso 14: el sistema de admisión y la segregación por región y año.
# Pasos 15 a 19: reprobar y abandonar. Naranja = reprobados, azul = promovidos.
# Paso 20: el grafo del experto y el que sale de la planilla.

REPROBADO, PROMOVIDO = "#C2610F", "#1F5FA0"
ROJO, DORADO = "#B03A48", "#8C6D1F"


def coma(v, decimales=1):
    """Un número con coma decimal y signo: +1,9."""
    return f"{v:+.{decimales}f}".replace(".", ",")


def curvas_por_anio(ax, anios, series, entrada=None, falso=None, titulo=None, etiqueta_y=None, cartel="entra el sistema nuevo"):
    """Un valor por año para cada grupo. series: lista de (etiqueta, valores, color) o (etiqueta, valores, color, estilo).

    entrada: primer año con el sistema nuevo (línea llena y fondo). falso: año de una entrada falsa (línea punteada).
    """
    if entrada is not None:
        ax.axvspan(entrada - 0.5, anios[-1] + 0.3, color=GRILLA, alpha=0.6, lw=0)
        ax.axvline(entrada - 0.5, color=TINTA, lw=1.4)
        ax.text(entrada - 0.45, 1.0, cartel, transform=ax.get_xaxis_transform(), va="top", fontsize=10, color=TINTA)
    if falso is not None:
        ax.axvline(falso - 0.5, color=ROJO, lw=1.4, ls=(0, (4, 3)))
        ax.text(falso - 0.45, 1.0, "entrada falsa", transform=ax.get_xaxis_transform(), va="top", fontsize=10, color=ROJO)
    for serie in series:
        etiqueta, valores, color = serie[:3]
        estilo = serie[3] if len(serie) > 3 else "-"
        ax.plot(anios, valores, color=color, lw=2.6, ls=estilo, marker="o", ms=6, label=etiqueta)
    ax.set_xticks(list(anios))
    ax.set_xlabel("año")
    if etiqueta_y:
        ax.set_ylabel(etiqueta_y)
    ax.grid(axis="y", color=GRILLA)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    if titulo:
        ax.set_title(titulo, loc="left")


def dibujar_alumnos(ax, alumnos, parejas=(), titulo=None, columna="nota", etiqueta_x="nota"):
    """Cada alumno es un círculo sobre la recta de la nota: arriba los reprobados, abajo los promovidos.

    Círculo lleno = abandona al año siguiente. alumnos: tabla con nombre, nota, reprueba y abandona.
    parejas: pares (nombre del reprobado, nombre del promovido) que se unen con una línea.
    """
    lugar = {}
    for reprueba, base, sentido in [(1, 1.0, 1), (0, 0.0, -1)]:
        vistos = {}
        for _, a in alumnos[alumnos.reprueba == reprueba].iterrows():
            k = vistos.get(a[columna], 0)                 # si dos tienen la misma nota, se apilan
            vistos[a[columna]] = k + 1
            lugar[a.nombre] = (a[columna], base + sentido * 0.34 * k)
            color = REPROBADO if reprueba else PROMOVIDO
            ax.scatter(*lugar[a.nombre], s=520, facecolor=color if a.abandona else "white", edgecolor=color,
                       linewidths=2.6, zorder=3)
            ax.text(*lugar[a.nombre], a.nombre[0], ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if a.abandona else color, zorder=4)
    for r, p in parejas:
        (x0, y0), (x1, y1) = lugar[r], lugar[p]
        ax.plot([x0, x1], [y0, y1], color=TINTA, lw=1.8, zorder=2)
    alto = max(y for _, y in lugar.values())
    bajo = min(y for _, y in lugar.values())
    ax.set_ylim(bajo - 0.3, alto + 0.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["promovidos", "reprobados"], fontsize=12)
    ax.get_yticklabels()[0].set_color(PROMOVIDO)
    ax.get_yticklabels()[1].set_color(REPROBADO)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(etiqueta_x + "      (círculo lleno: abandona)")
    ax.grid(axis="x", color=GRILLA)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, loc="left")


def abandono_por_nota(ax, d, titulo=None, minimo=20, desde=3.5, hasta=6.0, lineas=None):
    """% que abandona en cada nota, reprobados y promovidos. El área del círculo es cuántos alumnos hay.

    lineas: opcional, lista de (etiqueta, serie indexada por nota, color) para dibujar encima.
    """
    t = d[(d.nota >= desde) & (d.nota <= hasta)].groupby(["nota", "reprueba"]).abandona.agg(["mean", "size"]).reset_index()
    t = t[t["size"] >= minimo]
    for reprueba, color, nombre in [(1, REPROBADO, "reprobados"), (0, PROMOVIDO, "promovidos")]:
        g = t[t.reprueba == reprueba]
        ax.scatter(g.nota, 100 * g["mean"], s=np.clip(g["size"] / 25, 12, 900), color=color, alpha=0.75,
                   edgecolors="white", linewidths=0.8, label=nombre, zorder=3)
    for etiqueta, serie, color in (lineas or []):
        s = serie[(serie.index >= desde) & (serie.index <= hasta)]
        ax.plot(s.index, 100 * s.values, color=color, lw=2.4, label=etiqueta, zorder=2)
    ax.set_xlabel("nota (promedio general del año)")
    ax.set_ylabel("% que abandona al año siguiente")
    ax.grid(color=GRILLA)
    ax.set_axisbelow(True)
    leyenda = ax.legend(frameon=False, loc="upper right", fontsize=10)
    for h in leyenda.legend_handles:
        if hasattr(h, "set_sizes"):
            h.set_sizes([70])
    if titulo:
        ax.set_title(titulo, loc="left")


def dibujar_propension(ax, e, reprueba, zona=(0.01, 0.99), titulo=None):
    """Cuántos alumnos hay en cada valor de e, reprobados y promovidos. Fuera de la zona, fondo gris."""
    bordes = np.linspace(0, 1, 41)
    ax.axvspan(0, zona[0], color=APAGADO, alpha=0.7, lw=0)
    ax.axvspan(zona[1], 1, color=APAGADO, alpha=0.7, lw=0)
    for valor, color, nombre in [(0, PROMOVIDO, "promovidos"), (1, REPROBADO, "reprobados")]:
        ax.hist(e[reprueba == valor], bins=bordes, color=color, alpha=0.6, label=nombre)
    ax.set_yscale("log")
    ax.set_xlabel("e: probabilidad de reprobar según lo medido")
    ax.set_ylabel("alumnos (escala logarítmica)")
    ax.legend(frameon=False, loc="upper center", fontsize=10, ncol=2)
    ax.grid(axis="y", color=GRILLA)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, loc="left")


def dibujar_pesos(tipos, cada=100):
    """Dos paneles: los alumnos tal como vienen y con pesos. Cada círculo son `cada` alumnos.

    tipos: lista de (nombre, e, cantidad de alumnos). De cada tipo reprueba la fracción e.
    Con pesos, el área del círculo crece: 1/e para los reprobados, 1/(1 − e) para los promovidos.
    """
    fig, axs = plt.subplots(1, 2, figsize=(12, 1.2 + 1.5 * len(tipos)), sharey=True)
    for ax, con_pesos in zip(axs, [False, True]):
        for fila, (nombre, e, n) in enumerate(tipos):
            y = len(tipos) - 1 - fila
            n_rep = round(n * e / cada)
            n_pro = round(n * (1 - e) / cada)
            for k in range(n_rep + n_pro):
                es_rep = k < n_rep
                peso = (1 / e if es_rep else 1 / (1 - e)) if con_pesos else 1
                ax.scatter(k % 10 + (0 if es_rep else 0) , y + 0.0, s=0)      # reserva el lugar
                x = k if es_rep else 12 + (k - n_rep)
                ax.scatter(x, y, s=95 * peso, color=REPROBADO if es_rep else PROMOVIDO, alpha=0.85,
                           edgecolors="white", linewidths=0.6, zorder=3)
            if con_pesos:
                ax.text(-0.6, y + 0.38, f"cada uno pesa {1 / e:.2f}".replace(".", ","), fontsize=10, color=REPROBADO)
                ax.text(11.4, y + 0.38, f"cada uno pesa {1 / (1 - e):.2f}".replace(".", ","), fontsize=10, color=PROMOVIDO)
            else:
                ax.text(-0.6, y + 0.38, f"{round(n * e)} reprueban", fontsize=10, color=REPROBADO)
                ax.text(11.4, y + 0.38, f"{round(n * (1 - e))} promovidos", fontsize=10, color=PROMOVIDO)
        ax.set_yticks(range(len(tipos)))
        ax.set_yticklabels([f"{nombre}\ne = {e}".replace(".", ",") for nombre, e, _ in tipos][::-1], fontsize=11)
        ax.set_ylim(-0.6, len(tipos) - 0.25)
        ax.set_xlim(-1.2, 22.5)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_visible(False)
        ax.set_title("Con pesos" if con_pesos else f"Tal como vienen (cada círculo: {cada} alumnos)", loc="left")
    fig.tight_layout()
    plt.show()


def dibujar_efectos(metodos, etiqueta_x, xlim, vara=None, nombre_vara="hacer", decimales=1):
    """Un punto por método. metodos: lista de (nombre, valor, color) o (nombre, valor, color, (desde, hasta)).

    El cuarto elemento, si está, es el intervalo del 95 %. vara: el valor verdadero, si se conoce (línea punteada).
    """
    n = len(metodos)
    corrida = 0.012 * (xlim[1] - xlim[0])
    fig, ax = plt.subplots(figsize=(9.5, 1.3 + 0.7 * n))
    ax.axvline(0, color=GRIS, lw=1)
    if vara is not None:
        ax.axvline(vara, color=TINTA, lw=2, ls=(0, (4, 2)))
        ax.text(vara, -0.62, f"  {nombre_vara}: {coma(vara, decimales)}", color=TINTA, fontweight="semibold", va="center")
    for k, m in enumerate(metodos):
        nombre, v, c = m[:3]
        derecha = v
        if len(m) > 3 and m[3] is not None:
            ax.plot(m[3], [k, k], color=c, lw=3, alpha=0.45, zorder=1, solid_capstyle="round")
            derecha = m[3][1]
        ax.scatter([v], [k], s=160, color=c, zorder=2, edgecolors="white", linewidths=1.5)
        ax.text(derecha + corrida, k, coma(v, decimales), color=c, fontweight="bold", fontsize=12, va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels([m[0] for m in metodos], fontsize=12)
    ax.set_ylim(n - 0.4, -0.95)                          # el primero, arriba
    ax.set_xlim(*xlim)
    ax.set_xlabel(etiqueta_x)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRILLA)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()


# El grafo de Chile: las variables en columnas según cuándo ocurren.
POS_CHILE = {"grado": (0, 3.2), "municipal": (0, 1.2), "sobreedad": (0, -0.8),
             "nota_anterior": (1.7, 2.1), "asistencia_anterior": (1.7, 0.3),
             "nota": (3.5, 2.1), "asistencia": (3.5, 0.3),
             "reprueba": (5.2, 1.2), "abandona": (6.9, 1.2), "familia": (5.3, 3.3)}
ETIQUETA_CHILE = {"grado": "grado", "municipal": "escuela\nmunicipal", "sobreedad": "sobreedad",
                  "nota_anterior": "nota del\naño anterior", "asistencia_anterior": "asistencia del\naño anterior",
                  "nota": "nota", "asistencia": "asistencia", "reprueba": "reprueba", "abandona": "abandona",
                  "familia": "familia y ganas\n(no medido)"}
CAPA_CHILE = {"grado": 0, "municipal": 0, "sobreedad": 0, "nota_anterior": 1, "asistencia_anterior": 1,
              "nota": 2, "asistencia": 2, "reprueba": 3, "abandona": 4}
# Las flechas largas se curvan para no pasar por detrás de otra caja (negativo: hacia arriba)
CURVA_CHILE = {("grado", "reprueba"): -0.28, ("grado", "abandona"): -0.25, ("sobreedad", "reprueba"): 0.28,
               ("sobreedad", "abandona"): 0.25, ("municipal", "abandona"): 0.16, ("nota_anterior", "reprueba"): -0.12,
               ("asistencia_anterior", "reprueba"): 0.12, ("nota_anterior", "abandona"): -0.3,
               ("asistencia_anterior", "abandona"): 0.3}


def imposible_chile(desde, hacia):
    """Una flecha es imposible si va hacia atrás en el tiempo."""
    return CAPA_CHILE[desde] > CAPA_CHILE[hacia]


def a_flechas(matriz, nombres):
    """La matriz de gCastle como lista de pares. Devuelve (flechas con dirección, aristas sin dirección)."""
    m = np.asarray(matriz)
    con, sin = [], []
    for i, a in enumerate(nombres):
        for j, b in enumerate(nombres):
            if m[i, j] and m[j, i] and i < j:
                sin.append((a, b))
            elif m[i, j] and not m[j, i]:
                con.append((a, b))
    return con, sin


def grafo_chile(flechas, sin_direccion=(), titulo=None, experto=None, capas=True):
    """Dibuja un grafo con las variables de Chile ordenadas por el tiempo.

    flechas: pares (desde, hacia). sin_direccion: pares que el algoritmo no pudo orientar (línea gris sin punta).
    experto: las flechas del grafo del experto, para comparar. Entonces los colores son:
       gris oscuro = está en los dos · azul = sólo en éste · punteada clara = sólo en el del experto · rojo = imposible.
    Sin `experto`: naranja la flecha reprueba → abandona, azul las que llegan a reprueba, gris el resto.
    """
    flechas = list(flechas)
    nodos = [v for v in POS_CHILE if v != "familia" or any("familia" in f for f in flechas)]
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    techo, piso = 3.95, -1.75
    if capas:
        franjas = [(-0.85, 0.85, "el alumno y su escuela"), (0.85, 2.6, "año anterior"), (2.6, 4.4, "este año"),
                   (4.4, 6.05, "fin de año"), (6.05, 7.75, "año siguiente")]
        for k, (x0, x1, t) in enumerate(franjas):
            ax.add_patch(plt.Rectangle((x0, piso), x1 - x0, techo - piso, facecolor=GRILLA if k % 2 == 0 else FONDO,
                                       edgecolor="none", zorder=0))
            ax.text((x0 + x1) / 2, piso + 0.07, t, ha="center", va="bottom", fontsize=12, color=GRIS)
    cajas = {}
    for v in nodos:
        x, y = POS_CHILE[v]
        oculto = v == "familia"
        color = REPROBADO if v in ("reprueba", "abandona") else GRIS if oculto else TINTA
        cajas[v] = FancyBboxPatch((x - 0.72, y - 0.33), 1.44, 0.66, boxstyle="round,pad=0,rounding_size=0.12",
                                  facecolor=REPROBADO if v == "reprueba" else FONDO if oculto else "white",
                                  edgecolor=color, lw=2, ls=(0, (4, 3)) if oculto else "-", zorder=2)
        ax.add_patch(cajas[v])
        ax.text(x, y, ETIQUETA_CHILE[v], ha="center", va="center", fontsize=13, linespacing=1.0,
                color="white" if v == "reprueba" else color,
                fontweight="semibold" if v in ("reprueba", "abandona") else "normal", zorder=3)

    def trazo(a, b, color, lw, punta=True, estilo="-"):
        (x0, y0), (x1, y1) = POS_CHILE[a], POS_CHILE[b]
        if (a, b) in CURVA_CHILE:
            curva = f"arc3,rad={CURVA_CHILE[(a, b)]}"
        else:
            curva = "arc3,rad=0.4" if abs(x0 - x1) < 0.01 and abs(y0 - y1) > 1.5 else "arc3,rad=0.06"
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=curva, patchA=cajas[a], patchB=cajas[b],
                                     arrowstyle="-|>,head_length=8,head_width=4.5" if punta else "-",
                                     shrinkA=2, shrinkB=2, lw=lw, ls=estilo, color=color, zorder=1))

    n_imp = 0
    del_experto = set(experto or [])
    for a, b in flechas:
        if "familia" in (a, b):
            trazo(a, b, GRIS, 1.6, estilo=(0, (4, 3)))
        elif imposible_chile(a, b):
            trazo(a, b, ROJO, 2.6)
            n_imp += 1
        elif experto is not None:
            trazo(a, b, TINTA if (a, b) in del_experto else PROMOVIDO, 2.0 if (a, b) in del_experto else 2.6)
        elif (a, b) == ("reprueba", "abandona"):
            trazo(a, b, REPROBADO, 3.2)
        elif b == "reprueba":
            trazo(a, b, PROMOVIDO, 2.4)
        else:
            trazo(a, b, "#7C8794", 1.7)
    for a, b in sin_direccion:
        trazo(a, b, GRIS, 1.8, punta=False)
    if experto is not None:
        estan = set(flechas) | set(sin_direccion) | {(b, a) for a, b in sin_direccion}
        for a, b in experto:
            if (a, b) not in estan and "familia" not in (a, b):
                trazo(a, b, "#B7A992", 1.6, estilo=(0, (2, 3)))
    ax.set_xlim(-0.85, 7.75)
    ax.set_ylim(piso, techo)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo + (f"  ·  {n_imp} flechas imposibles" if n_imp else ""), loc="left", pad=8)
    fig.tight_layout()
    plt.show()


# --- Clase 10 de la UNO: las visitas médicas (pasos 21 a 26) --------------------
# Verde azulado = empezó a recibir visitas; gris = nunca; azul = siempre; naranja = dejó.

COLOR_GRUPO = {"siempre": "#1F5FA0", "empezó": "#1F8A8A", "nunca": "#8A94A0", "dejó": "#C2610F"}
POS_VISITAS = {"matricula": (0.0, 2.0), "volumen": (0.0, 0.0), "afinidad": (4.1, -0.75),
               "visita": (2.6, 1.0), "share": (5.6, 1.0)}
ETIQUETA_VISITAS = {"matricula": "matrícula\nnueva", "volumen": "volumen\nde recetas", "afinidad": "afinidad\npor A",
                    "visita": "visita", "share": "share de las\npromocionadas"}
FLECHAS_VISITAS = [("matricula", "volumen"), ("matricula", "visita"), ("volumen", "visita"), ("afinidad", "visita"),
                   ("afinidad", "share"), ("matricula", "share"), ("visita", "share")]
CURVA_VISITAS = {("matricula", "share"): -0.36}


def grafo_visitas(flechas=FLECHAS_VISITAS, ocultos=("afinidad",), fijos=(), intervenidos=(), resaltar=(), titulo=None):
    """El grafo del mundo de las visitas, con los nombres escritos.

    ocultos: lo que no está en los datos (borde punteado). fijos: lo que se fija (lleno).
    intervenidos: lo que se decide desde afuera (cuadrado lleno; las flechas que le entraban se cortan).
    resaltar: flechas que se dibujan en rojo.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ancho, alto = 2.1, 0.66
    for v, (x, y) in POS_VISITAS.items():
        lleno = v in fijos or v in intervenidos
        oculto = v in ocultos
        ax.add_patch(FancyBboxPatch((x - ancho / 2, y - alto / 2), ancho, alto,
                                    boxstyle=f"round,pad=0,rounding_size={0.08 if v in intervenidos else 0.3}",
                                    facecolor=TINTA if lleno else FONDO if oculto else "white",
                                    edgecolor=GRIS if oculto else TINTA, lw=2.4,
                                    ls=(0, (4, 3)) if oculto else "-", zorder=2))
        ax.text(x, y, ETIQUETA_VISITAS[v], ha="center", va="center", fontsize=12.5, fontweight="semibold",
                color="white" if lleno else GRIS if oculto else TINTA, zorder=3, linespacing=1.1)
        if oculto:
            ax.text(x, y - alto / 2 - 0.08, "no está en los datos", ha="center", va="top", fontsize=10, color=GRIS)
        if v in fijos:
            ax.text(x, y - alto / 2 - 0.08, "fijada", ha="center", va="top", fontsize=10, color=TINTA, fontweight="semibold")
        if v in intervenidos:
            ax.text(x, y + alto / 2 + 0.08, "la decide el plan", ha="center", va="bottom", fontsize=10, color=TINTA,
                    fontweight="semibold")
    for desde, hacia in flechas:
        (x0, y0), (x1, y1) = POS_VISITAS[desde], POS_VISITAS[hacia]
        dx, dy = x1 - x0, y1 - y0
        # salir y llegar por el borde de la caja
        t0 = min(ancho / 2 / abs(dx) if dx else 9, alto / 2 / abs(dy) if dy else 9)
        cortada = hacia in intervenidos
        color = CORTADA if cortada else ROJO if (desde, hacia) in resaltar else TINTA
        ax.add_patch(FancyArrowPatch((x0 + dx * (t0 + 0.02), y0 + dy * (t0 + 0.02)), (x1 - dx * (t0 + 0.02), y1 - dy * (t0 + 0.02)),
                                     arrowstyle="-|>", mutation_scale=20, lw=2.4, color=color,
                                     ls=(0, (4, 3)) if cortada else "-",
                                     connectionstyle=f"arc3,rad={CURVA_VISITAS.get((desde, hacia), 0)}", zorder=1))
    ax.set_xlim(-1.5, 9.5)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        fig.suptitle(titulo, fontsize=15, fontweight="semibold", x=0.04, ha="left")
    fig.tight_layout()
    plt.show()


def curvas_por_mes(ax, tabla, colores=COLOR_GRUPO, fotos=(8, 24, 32), ventana=None, falsa=None, titulo=None,
                   etiqueta_y="share de las promocionadas (%)", estilos=None, leyenda="upper left"):
    """Una curva por columna de `tabla` (índice: mes).

    fotos: meses de las fotos de las listas (líneas finas). ventana: (desde, hasta), los meses que no se usan (fondo).
    falsa: mes de una visita falsa (línea punteada roja).
    """
    if ventana:
        ax.axvspan(ventana[0] - 0.5, ventana[1] + 0.5, color=GRILLA, alpha=0.7, lw=0)
        ax.text((ventana[0] + ventana[1]) / 2, 0.02, "no se sabe quién ya recibía visitas", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10, color=GRIS)
    for letra, m in zip("ABC", fotos or ()):
        ax.axvline(m, color=TINTA, lw=1, ls=(0, (1, 2)))
        ax.text(m, 1.0, f"foto {letra}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10, color=TINTA)
    if falsa is not None:
        ax.axvline(falsa - 0.5, color=ROJO, lw=1.6, ls=(0, (4, 3)))
        ax.text(falsa - 0.3, 0.97, "visita falsa", transform=ax.get_xaxis_transform(), va="top", fontsize=10, color=ROJO)
    for col in tabla.columns:
        ax.plot(tabla.index, tabla[col], color=colores.get(col, TINTA), lw=2.6, label=col,
                ls=(estilos or {}).get(col, "-"))
    ax.set_xlabel("mes")
    ax.set_ylabel(etiqueta_y)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.grid(axis="y", color=GRILLA)
    ax.set_axisbelow(True)
    if leyenda:
        ax.legend(frameon=False, loc=leyenda, fontsize=10, ncol=2)
    if titulo:
        ax.set_title(titulo, loc="left", pad=18)


def barras_diferencia(ax, serie, fotos=(8, 24, 32), ventana=None, titulo=None, etiqueta_y="empezó − nunca (puntos)", color="#1F8A8A"):
    """La diferencia entre dos grupos, mes a mes, como puntos unidos."""
    if ventana:
        ax.axvspan(ventana[0] - 0.5, ventana[1] + 0.5, color=GRILLA, alpha=0.7, lw=0)
    for letra, m in zip("ABC", fotos or ()):
        ax.axvline(m, color=TINTA, lw=1, ls=(0, (1, 2)))
        ax.text(m, 1.0, f"foto {letra}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10, color=TINTA)
    ax.axhline(0, color=GRIS, lw=1)
    ax.plot(serie.index, serie.values, color=color, lw=2.2, marker="o", ms=5)
    ax.set_xlabel("mes")
    ax.set_ylabel(etiqueta_y)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.grid(axis="y", color=GRILLA)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, loc="left", pad=18)


def miles(n):
    """Un número entero con punto de miles: 22.221."""
    return f"{n:,.0f}".replace(",", ".")


def dibujar_cantidades(filas, etiqueta_x, xlim, vara=None, nombre_vara=""):
    """Un punto por fila, para cantidades (recetas). filas: (nombre, valor, color) o (nombre, valor, color, (desde, hasta))."""
    n = len(filas)
    corrida = 0.012 * (xlim[1] - xlim[0])
    fig, ax = plt.subplots(figsize=(9.5, 1.3 + 0.7 * n))
    if vara is not None:
        ax.axvline(vara, color=TINTA, lw=2, ls=(0, (4, 2)))
        ax.text(vara, -0.62, f"  {nombre_vara}: {miles(vara)}", color=TINTA, fontweight="semibold", va="center")
    for k, fila in enumerate(filas):
        nombre, v, c = fila[:3]
        derecha = v
        if len(fila) > 3:
            ax.plot(fila[3], [k, k], color=c, lw=3, alpha=0.45, zorder=1, solid_capstyle="round")
            derecha = fila[3][1]
        ax.scatter([v], [k], s=160, color=c, zorder=2, edgecolors="white", linewidths=1.5)
        ax.text(derecha + corrida, k, miles(v), color=c, fontweight="bold", fontsize=12, va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels([fila[0] for fila in filas], fontsize=12)
    ax.set_ylim(n - 0.4, -0.95)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(lambda v, _: miles(v))
    ax.set_xlabel(etiqueta_x)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRILLA)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()