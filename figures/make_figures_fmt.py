"""
make_figures.py — Figuras 1 a 6 del artículo 1 (CMN 2026).

Uso:   python make_figures.py            -> dibuja las seis figuras
       python make_figures.py 3 4        -> dibuja solo las figuras 3 y 4

Lee los datos de la subcarpeta datos/ y guarda los PNG en figuras/.
Requisitos: Python 3.9+, numpy, pandas, matplotlib.

Parámetros que se pueden cambiar sin tocar el resto: bloque "AJUSTES" de abajo
(tamaño, fuentes, resolución, colores, nombres de los modelos). Dentro de cada
función hay comentarios en los sitios donde suele interesar tocar algo
(límites de ejes, títulos, leyendas).

Figuras:
  1  Esquema: perfil de temperatura normal / con inversión y método valle–montaña
      dibujo conceptual
  2  Curvas de entrenamiento de ANN-13 y ANN-20 (RMSE por época)
      ann_training_curves.csv
  3  Skill frente a persistencia según el horizonte
      models_gijon_montevil.csv, models_santander_pm10.csv, models_santander_tetuan.csv, models_santander_guarnizo.csv
  4  Cambio de RMSE al quitar grupos de entradas
      input_ablation.csv, input_ablation_ann20.csv
  5  Efecto del periodo de entrenamiento
      training_window_pandemic.csv, annual_mean_pm.csv
  6  Comparación de modelos (ARX frente al mejor no lineal; ANN-20 frente a ANN-13)
      models_gijon_montevil.csv, models_santander_pm10.csv, models_santander_tetuan.csv, models_santander_guarnizo.csv
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================== AJUSTES ==================================
AQUI = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(AQUI, "datos")
SALIDA = os.path.join(AQUI, "figuras")
ANCHO = 7.2            # ancho de la figura en pulgadas (7.2 in = página completa, 183 mm)
DPI = 400              # resolución del PNG
FUENTE = "Arial" #"DejaVu Sans" # p. ej. "Arial" si la tienes instalada
TAM = dict(base=9, ejes=8, pequeno=7)   # tamaños de letra (pt)
FORMATOS = ["png", "eps", "tiff"]
DPI_TIFF = 600
NOMBRES_REVISTA = True
unidad = r"$\mu\mathrm{g}\,\mathrm{m}^{-3}$"

# Colores de cada modelo (figura 3) y de cada caso (figuras 5 y 6)
COL_MODELO = {"ARX": "#9dc3e6", "ANN-13": "#7f7f7f", "Gradient boosting": "#1f4e79", "ANN-20": "#c55a11"}
COL_CASO = {"Gijón PM10": "#1f4e79", "Gijón PM2.5": "#5b9bd5", "Santander Centro": "#c55a11",
            "Santander Tetuán": "#e3a06b", "Santander Guarnizo": "#8c564b"}
# Nombres internos de los modelos en los CSV -> nombres del artículo
NOMBRE = {"ARX (refined inputs)": "ARX", "ANN original": "ANN-13", "ANN refined": "ANN-20",
          "Gradient boosting": "Gradient boosting", "Persistence": "Persistence"}
# ========================================================================

plt.rcParams.update({
    "font.family": FUENTE, "font.size": TAM["base"], "axes.titlesize": TAM["base"],
    "axes.labelsize": TAM["ejes"], "xtick.labelsize": TAM["pequeno"], "ytick.labelsize": TAM["pequeno"],
    "legend.fontsize": TAM["pequeno"], "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": DPI, "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 3,
})
os.makedirs(SALIDA, exist_ok=True)


def letra(ax, l, dx=-0.18, dy=1.03):
    """Letra de panel (a, b, c...) arriba a la izquierda."""
    ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=TAM["base"] + 1, va="bottom")


def guardar(fig, nombre):
    """Guarda la figura en todos los FORMATOS. Si un formato falla, avisa y sigue con el resto."""
    import io
    from PIL import Image
    if NOMBRES_REVISTA:                                   # "fig3_skill_vs_horizon" -> "Fig3"
        nombre = "Fig" + nombre.split("_")[0][3:]
    for fmt in FORMATOS:
        ruta = os.path.join(SALIDA, f"{nombre}.{fmt}")
        try:
            if fmt in ("tif", "tiff"):
                buf = io.BytesIO()                        # se dibuja en memoria y se guarda una sola vez
                fig.savefig(buf, format="png", dpi=DPI_TIFF, facecolor="white")
                buf.seek(0)
                with Image.open(buf) as im:
                    im.convert("RGB").save(ruta, dpi=(DPI_TIFF, DPI_TIFF))
            else:
                fig.savefig(ruta)
            print("guardada", ruta)
        except Exception as e:
            print(f"ERROR al guardar {ruta}: {type(e).__name__}: {e}")
    plt.close(fig)


def leer(nombre):
    return pd.read_csv(os.path.join(DATOS, nombre))


def eje_horizonte(ax):
    ax.set_xscale("log"); ax.set_xticks([1, 3, 6, 12, 24]); ax.set_xticklabels(["1", "3", "6", "12", "24"])
    ax.minorticks_off(); ax.set_xlabel("Lead time (h)")


# Figura 1 --------------------------------------------------------------- 
def figura1():
    """Esquema conceptual (no usa datos). Cambia alturas, temperaturas y textos a tu gusto."""
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 3.0), gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1.4]))
    # (a) perfiles de temperatura
    ax = axs[0]; z = np.linspace(0, 600, 100)
    t_normal = 15 - 0.0065 * z                                   # gradiente estándar, −0.65 °C/100 m
    t_inv = np.where(z < 200, 8 + 0.02 * z, 12 - 0.0065 * (z - 200))   # inversión en los primeros 200 m
    ax.plot(t_normal, z, color="0.4", lw=1.5, label="Normal profile")
    ax.plot(t_inv, z, color="#c55a11", lw=1.8, label="Thermal inversion")
    ax.axhspan(0, 200, color="#fdd49e", alpha=0.5, lw=0); ax.text(8.3, 150, "pollutants\ntrapped", fontsize=TAM["pequeno"], color="#8c510a")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Height (m)"); ax.legend(loc="upper left", bbox_to_anchor=(0.6, 1.04))
    ax.set_title("Temperature profiles", loc="left"); letra(ax, "a")
    # (b) método valle–montaña
    ax = axs[1]; x = np.linspace(0, 10, 200)
    terreno = 26 + 384 / (1 + np.exp(-(x - 6.5) * 2.2))            # del valle (26 m) a la montaña (410 m)
    ax.fill_between(x, 0, terreno, color="#d9d9d9", lw=0); ax.plot(x, terreno, color="0.4", lw=1)
    ax.plot(1.5, 26 + 15, "v", color="#1f4e79", ms=8); ax.text(2.0, 80, "Valley station\nT_valley", ha="center", fontsize=TAM["pequeno"])
    ax.plot(9.2, 410 + 15, "v", color="#c55a11", ms=8); ax.text(9.2, 450, "Mountain station\nT_mountain", ha="center", fontsize=TAM["pequeno"])
    ax.annotate("", xy=(9.7, 410), xytext=(9.7, 26), arrowprops=dict(arrowstyle="<->", color="0.3"))
    ax.text(9.85, 210, "ΔT = T_mountain − T_valley\nΔT > 0: inversion", fontsize=TAM["pequeno"], va="center")
    ax.set_xlim(0, 13); ax.set_ylim(0, 560); ax.set_xticks([]); ax.set_ylabel("Height (m)")
    ax.set_title("Valley–mountain method", loc="left"); letra(ax, "b", dx=-0.12)
    guardar(fig, "fig1_schematic")


# Figura 2 --------------------------------------------------------------- 
def figura2():
    """Curvas de entrenamiento (Gijón PM2.5, 1 h, tres semillas)."""
    T = leer("ann_training_curves.csv")
    #col = {0: "#1f4e79", 1: "#4a90c2", 2: "#9ecae1"}
    col = {0: "#2ca02c", 1: "#1f77b4", 2: "#d62728"}

    fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, nm, l in zip(axs, ["ANN-13", "ANN-20"], "ab"):
        g = T[T.model == nm]
        for s in (0, 1, 2):
            d = g[g.seed == s]; be = d.best_epoch.iloc[0]
            ax.plot(d.epoch, d.val_RMSE, color=col[s], lw=1.1, label=f"Validation, seed {s}")
            ax.plot(be, d.val_RMSE.iloc[be - 1], "o", color=col[s], ms=4.5)          # mejor época
            ax.plot(d.epoch.iloc[-1], d.val_RMSE.iloc[-1], "x", color=col[s], ms=5)   # fin del entrenamiento
            if s == 0 and len(d) < 300:
                ax.axvspan(be, d.epoch.iloc[-1], color="#fdd49e", alpha=0.5, lw=0, zorder=0)
        d = g[g.seed == 0]; ax.plot(d.epoch, d.train_RMSE, color="0.45", lw=1.0, ls="--", label="Training, seed 0")
        ax.set_xlim(0, 310); ax.set_ylim(4.8, 8.0)          # límites del eje (cortado en 8 µg m⁻³)
        ax.set_xlabel("Epoch")
        ax.set_title(f"{nm}: best epoch {', '.join(map(str, g.groupby('seed').best_epoch.first()))}", loc="left")
        letra(ax, l)
    axs[0].set_ylabel(f"RMSE ({unidad})"); axs[1].legend(loc="upper right")
    axs[1].text(160, 5.85, "shaded: 25 epochs\nwithout improvement", fontsize=TAM["pequeno"], color="#8c510a")
    guardar(fig, "fig2_ann_training")


def tabla_modelos():
    R = pd.concat([leer(f) for f in ["models_gijon_montevil.csv", "models_santander_pm10.csv",
                                     "models_santander_tetuan.csv", "models_santander_guarnizo.csv"]])
    R["model"] = R.model.map(NOMBRE)
    # RMSE medio por caso, horizonte y modelo (las redes, media de las tres semillas)
    return R.groupby(["pm", "H", "model"], sort=False).RMSE.mean().unstack("model")


PANELES = [("GIJ_MONTEVIL_PM10", "Gijón PM10"), ("GIJ_MONTEVIL_PM25", "Gijón PM2.5"),
           ("SAN_STDR_CENTRO", "Santander Centro"), ("SAN_TETUAN", "Santander Tetuán"),
           ("SAN_GUARNIZO", "Santander Guarnizo")]


# Figura 3 --------------------------------------------------------------- 
def figura3():
    """Skill = 1 − RMSE(modelo)/RMSE(persistencia) en el año de test."""
    A = tabla_modelos()
    SS = 1 - A.div(A["Persistence"], axis=0)
    fig, axs = plt.subplots(2, 3, figsize=(ANCHO, 4.8), sharey=True, gridspec_kw=dict(wspace=0.1, hspace=0.55))
    pos = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1], axs[1, 2]]
    for ax, (pm, tt), l in zip(pos, PANELES, "abcde"):
        s = SS.loc[pm]
        for m in ["ARX", "ANN-13", "Gradient boosting", "ANN-20"]:
            ax.plot(s.index, s[m], marker="o", ms=3.5, lw=1.8 if m == "ANN-20" else 1.1, color=COL_MODELO[m], label=m)
            #ax.plot(range(len(s.index)), s[m], marker="o", ms=3.5, lw=1.8 if m == "ANN-20" else 1.1, color=COL_MODELO[m], label=m)
            #ax.set_xticks(range(len(s.index)), s.index)
        #ax.axhline(0, color="0.5", lw=0.6, ls="--"); 
        eje_horizonte(ax); ax.margins(0.05)
        ax.set_ylim(0.0, 0.30)
        ax.set_title(tt + (" PM10" if tt.startswith("Santander") else ""), loc="left"); letra(ax, l)
    for a in axs[:, 0]: a.set_ylabel("Skill vs persistence")
    h, lb = axs[0, 0].get_legend_handles_labels(); axs[0, 2].axis("off"); axs[0, 2].legend(h, lb, loc="center left")
    guardar(fig, "fig3_skill_vs_horizon")


# Figura 4 --------------------------------------------------------------- 
def figura4():
    """Cambio de RMSE (%) al quitar entradas, respecto al conjunto completo."""
    A = pd.concat([leer("input_ablation.csv"), leer("input_ablation_ann20.csv")]); A = A[A.H.isin([1, 6])]
    P = A.pivot_table(index=["case", "H", "model"], columns="inputs", values="RMSE")
    D = 100 * (P.div(P["All inputs"], axis=0) - 1)
    sets = [("Without stability (ΔT, mountain T)", "Without stability inputs", "#9ecae1"),
            ("Calendar + PM lags (no meteorology)", "Calendar + lags only", "#4292c6"),
            ("PM lags only", "Lags only", "#08306b")]
    modelos = ["ARX", "Gradient boosting", "ANN-20"]
    casos = [("Gijón PM10", "Gijón PM10"), ("Gijón PM2.5", "Gijón PM2.5"), ("Santander PM10", "Santander Centro PM10")]
    fig, axs = plt.subplots(2, 3, figsize=(ANCHO, 4.3), sharey=True, gridspec_kw=dict(hspace=0.55, wspace=0.1))
    w = 0.26; x = np.arange(3)
    for j, (ck, cl) in enumerate(casos):
        for i, H in enumerate((1, 6)):
            ax = axs[i, j]
            for k, (sk, sl, c) in enumerate(sets):
                ax.bar(x + (k - 1) * w, [D.loc[(ck, H, m), sk] for m in modelos], w, color=c,
                       label=sl if (i == 0 and j == 0) else None, zorder=2)
            ax.axhline(0, color="0.3", lw=0.7); ax.set_xticks(x)
            ax.set_xticklabels(["ARX", "Gradient\nboosting", "ANN-20"])
            ax.set_title(f"{cl} ({H} h)"); ax.set_ylim(-1.5, 10)      # límites del eje vertical
            if j == 0: ax.set_ylabel("RMSE change (%)")
            letra(ax, "abcdef"[i * 3 + j], dx=-0.25 if j == 0 else -0.08)
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    guardar(fig, "fig4_input_ablation")


# Figura 5 --------------------------------------------------------------- 
def figura5():
    """Nivel anual de PM y efecto de la ventana de entrenamiento a 6 h."""
    yr = leer("annual_mean_pm.csv").set_index("year")
    TW = leer("training_window_pandemic.csv")
    casos = [("Gijón PM10", "GIJ_MONTEVIL_PM10", "#0072B2"),
    ("Gijón PM2.5", "GIJ_MONTEVIL_PM25", "#D55E00"),
    ("Santander Centro PM10", "SAN_STDR_CENTRO", "#009E73")]
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 3.0), gridspec_kw=dict(wspace=0.55)); fig.subplots_adjust(bottom=0.3)
    ax = axs[0]
    for lab, c, col in casos: ax.plot(yr.index, yr[c], marker="o", ms=3.5, color=col, lw=1.4)
    ax.axvspan(2019.6, 2021.5, color="0.9", zorder=0)
    ax.text(2020.55, 0.04, "pandemic\nyears", transform=ax.get_xaxis_transform(), ha="center", fontsize=TAM["pequeno"], color="0.4")
    ax.set_xticks(range(2020, 2027)); ax.set_xticklabels(["'20", "'21", "'22", "'23", "'24", "'25", "'26*"])
    ax.set_ylabel(f"Annual mean PM ({unidad})"); ax.set_xlabel("Year"); ax.set_ylim(0, 30); ax.set_title("PM level by year", loc="left")
    HORIZONTE = 6                                           # horizonte de los paneles b y c (1, 6 o 24)
    T = TW[TW.H == HORIZONTE].copy(); T["start"] = T.window.str[:4].astype(int)
    base = T[T.start == 2020].set_index(["case", "model"]).RMSE
    T["dRMSE"] = 100 * (T.RMSE / T.set_index(["case", "model"]).index.map(base).values - 1)
    for ax, var, yl, tt in [(axs[1], "bias", f"Bias at {HORIZONTE} h ({unidad})", "Forecast bias"),
                            (axs[2], "dRMSE", f"RMSE change at {HORIZONTE} h (%)", "RMSE vs 2020 start")]:
        for lab, c, col in casos:
            for mdl, ls, mk in [("ARX", "-", "o"), ("Gradient boosting", "--", "s")]:
                s = T[(T.case == lab) & (T.model == mdl)].sort_values("start")
                ax.plot(s.start, s[var], ls=ls, marker=mk, ms=3.5, color=col, lw=1.2)
        ax.axhline(0, color="0.5", lw=0.6, ls=":"); ax.set_xticks([2020, 2022, 2023])
        ax.set_xlabel("First training year"); ax.set_ylabel(yl); ax.set_title(tt, loc="left"); ax.margins(x=0.12, y=0.1)
    for ax, l in zip(axs, "abc"): letra(ax, l, dx=-0.32)
    h = [Line2D([], [], color=col, lw=1.4, label=lab) for lab, _, col in casos] + \
        [Line2D([], [], color="0.3", ls="-", marker="o", ms=3.5, label="ARX"),
         Line2D([], [], color="0.3", ls="--", marker="s", ms=3.5, label="Gradient boosting")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    guardar(fig, "fig5_training_window")


# Figura 6 (solo 2 paneles)--------------------------------------------------------------- 
'''def figura6():
    """(a) ARX frente al mejor modelo no lineal; (b) mejora de ANN-20 sobre ANN-13."""
    A = tabla_modelos()
    gapARX = 100 * (A["ARX"] / A[["Gradient boosting", "ANN-13", "ANN-20"]].min(axis=1) - 1)
    gainANN = 100 * (1 - A["ANN-20"] / A["ANN-13"])
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 3.2), gridspec_kw=dict(wspace=0.35)); fig.subplots_adjust(bottom=0.3)
    for ax, ser, yl, tt in [(axs[0], gapARX, "ARX above best (%)", "ARX vs best non-linear"),
                            (axs[1], gainANN, "RMSE reduction (%)", "ANN-20 vs ANN-13")]:
        for (pm, lab), mk in zip(PANELES, "ooss s".replace(" ", "")):
            s = ser.loc[pm]; ax.plot(s.index, s.values, marker=mk, ms=3.5, lw=1.2, color=COL_CASO[lab], label=lab)
        ax.axhline(0, color="0.5", lw=0.6, ls=":"); eje_horizonte(ax); ax.set_ylabel(yl); ax.set_title(tt, loc="left"); ax.margins(0.08)
    for ax, l in zip(axs, "ab"): letra(ax, l, dx=-0.2)
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    guardar(fig, "fig6_models")

'''

# Figura 6 (3 paneles)--------------------------------------------------------------- 
def figura6():
    """(a) ARX frente al mejor no lineal; (b) ANN-20 frente a ANN-13;
    (c) cambio de RMSE de gradient boosting al quitar entradas (repite parte de la Fig. 4)."""
    from matplotlib.patches import Patch
    A = tabla_modelos()
    gapARX = 100 * (A["ARX"] / A[["Gradient boosting", "ANN-13", "ANN-20"]].min(axis=1) - 1)
    gainANN = 100 * (1 - A["ANN-20"] / A["ANN-13"])
    I = leer("input_ablation.csv"); I = I[I.model == "Gradient boosting"]
    P = I.pivot_table(index=["case", "H"], columns="inputs", values="RMSE")
    stab = 100 * (P["Without stability (ΔT, mountain T)"] / P["All inputs"] - 1)
    met = 100 * (P["Calendar + PM lags (no meteorology)"] / P["All inputs"] - 1)
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 3.3), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1.25]))
    fig.subplots_adjust(bottom=0.36)
    for ax, ser, yl, tt in [(axs[0], gapARX, "ARX above best (%)", "ARX vs best non-linear"),
                            (axs[1], gainANN, "RMSE reduction (%)", "ANN-20 vs ANN-13")]:
        for (pm, lab), mk in zip(PANELES, "oosss"):
            s = ser.loc[pm]; ax.plot(s.index, s.values, marker=mk, ms=3.5, lw=1.2, color=COL_CASO[lab], label=lab)
        ax.axhline(0, color="0.5", lw=0.6, ls=":"); eje_horizonte(ax); ax.set_ylabel(yl); ax.set_title(tt, loc="left"); ax.margins(0.08)
    # (c) barras: naranja = sin ΔT ni T de montaña; azul = sin meteorología
    ax = axs[2]
    orden = [("Gijón PM10", "Gijón\nPM10"), ("Gijón PM2.5", "Gijón\nPM2.5"), ("Santander PM10", "Santander\nCentro")]
    x = 0; ticks = []
    for c, cl in orden:
        for H in (1, 6, 24):
            ax.bar(x - 0.18, stab.loc[(c, H)], 0.36, color="#c55a11"); ax.bar(x + 0.18, met.loc[(c, H)], 0.36, color="#9dc3e6")
            ticks.append(x); x += 1
        x += 0.6
    ax.set_xticks(ticks); ax.set_xticklabels(["1", "6", "24"] * 3); ax.axhline(0, color="0.4", lw=0.6)
    ax.set_ylim(-1, 12.5)                                  # límites del eje vertical del panel c
    for i, (c, cl) in enumerate(orden):
        ax.text(np.mean(ticks[3 * i:3 * i + 3]), -0.12, cl, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=TAM["pequeno"])
    ax.set_xlabel("Lead time (h)", labelpad=22); ax.set_ylabel("RMSE change (%)"); ax.set_title("Removing inputs (GB)", loc="left")
    ax.legend(handles=[Patch(color="#c55a11", label="without ΔT, mountain T"), Patch(color="#9dc3e6", label="without meteorology")], loc="upper left")
    for ax, l in zip(axs, "abc"): letra(ax, l, dx=-0.3)
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=5, bbox_to_anchor=(0.45, 0.0))
    guardar(fig, "fig6_models")


#--------------------------------------------------------------- 

FIGURAS = {1: figura1, 2: figura2, 3: figura3, 4: figura4, 5: figura5, 6: figura6}
if __name__ == "__main__":
    pedidas = [int(a) for a in sys.argv[1:]] or list(FIGURAS)
    for n in pedidas:
        FIGURAS[n]()
