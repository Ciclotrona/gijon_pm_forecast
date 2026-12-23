"""
Uso (en una carpeta con este fichero, pm_models.py y master_hourly.pkl):

    python run_data.py            # todo: Gijón + Santander + Deva/Ronzón (~20–40 min)
    python run_data.py --rapido   # solo Gijón PM2.5 a 1 y 6 h, para probar (~1–2 min)

Escribe los resultados en la subcarpeta resultados/:
    models_<caso>.csv          métricas de test por modelo, horizonte y semilla
    tabla_resumen.csv          RMSE y R² de test (redes: predicción media de 3 semillas),
                               como en las Tablas 2 y 3
    skill_vs_persistence.csv   SS = 1 − RMSE/RMSE_persistencia (Fig. de skill)
    gijon_deva_vs_ronzon.csv   comparación ΔT Ronzón / Deva / sin ΔT (sección 4.4)

Requisitos: Python 3.9+, numpy, pandas, scikit-learn (los resultados del
artículo se obtuvieron con scikit-learn 1.9.1, pandas 3.0 y numpy 2.5).
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from pm_models import run_site, met_feats, metrics          # funciones de los modelos

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

RAPIDO = "--rapido" in sys.argv
OUT = os.path.join(AQUI, "resultados"); os.makedirs(OUT, exist_ok=True)

# 1) Tabla horaria (UTC). Columnas: ver la hoja README de master_hourly_clean.xlsx.
M = pd.read_pickle(os.path.join(AQUI, "master_hourly.pkl"))
print("Tabla horaria:", M.shape, M.index.min(), "→", M.index.max())

# 2) Casos del artículo: (columna de PM, estación meteo del valle, columna de ΔT,
#    estación de montaña, columna de radiación, etiqueta, horizontes)
CASOS = [
    ("GIJ_MONTEVIL_PM10", "GIJ", "DT_GR", "RON", "OVI_RAD", "Gijon_PM10",       (1, 3, 6, 12, 24)),
    ("GIJ_MONTEVIL_PM25", "GIJ", "DT_GR", "RON", "OVI_RAD", "Gijon_PM25",       (1, 3, 6, 12, 24)),
    ("SAN_STDR_CENTRO",   "SAN", "DT_SV", "VIL", "SAN_RAD", "Santander_Centro", (1, 3, 6, 12, 24)),
    ("SAN_TETUAN",        "SAN", "DT_SV", "VIL", "SAN_RAD", "Santander_Tetuan", (1, 6, 24)),
    ("SAN_GUARNIZO",      "SAN", "DT_SV", "VIL", "SAN_RAD", "Santander_Guarnizo", (1, 6, 24)),
]
if RAPIDO:
    CASOS = [("GIJ_MONTEVIL_PM25", "GIJ", "DT_GR", "RON", "OVI_RAD", "Gijon_PM25", (1, 6))]

# 3) Entrenar y evaluar (partición cronológica dentro de make_sets:
#    entrenamiento hasta oct-2024, validación nov-2024–oct-2025, test nov-2025–oct-2026)
nombres = {"ANN original": "ANN-13", "ANN refined": "ANN-20", "ARX (refined inputs)": "ARX"}
filas = []
for pm, site, dt, mtn, rad, label, hs in CASOS:
    t0 = time.time()
    res, preds = run_site(M, pm, site, dt, mtn, rad, label, horizons=hs)
    res.to_csv(os.path.join(OUT, f"models_{label}.csv"), index=False)   # una fila por semilla
    # Tablas 2 y 3: para las redes se puntúa la predicción MEDIA de las tres semillas
    for H, P in preds.items():
        for col in P.columns.drop("obs"):
            m = metrics(P.obs.values, P[col].values)
            filas.append(dict(site=label, H=H, modelo=nombres.get(col, col), RMSE=m["RMSE"], R2=m["R2"], NSD=m["NSD"]))
    print(f"{label}: {time.time()-t0:.0f} s")

# 4) Tabla resumen y skill frente a persistencia
T = pd.DataFrame(filas)
T.round(3).to_csv(os.path.join(OUT, "tabla_resumen.csv"), index=False)

pers = T[T.modelo == "Persistence"].set_index(["site", "H"]).RMSE
T["SS"] = 1 - T.RMSE / [pers[k] for k in zip(T.site, T.H)]
T[T.modelo != "Persistence"].round(3).to_csv(os.path.join(OUT, "skill_vs_persistence.csv"), index=False)
print(T.pivot_table(index=["site", "H"], columns="modelo", values="RMSE", sort=False).round(2).to_string())

# 5) Sección 4.4: ΔT de Ronzón frente a ΔT de Deva (corregido) y sin ΔT,
#    en el periodo común (entrenamiento jul-2025–mar-2026, test abr–sep-2026).
if not RAPIDO:
    nos = lambda F: F[[c for c in F.columns if not c.startswith("doy")]]
    filas = []
    for pm in ["GIJ_MONTEVIL_PM10", "GIJ_MONTEVIL_PM25"]:
        for H in (1, 3, 6, 12, 24):
            y = M[pm]; base = nos(met_feats(M, "GIJ", extra=["OVI_RAD"]))
            for k in (0, 1, 2, 23):
                base[f"PM_lag{k}"] = y.shift(k)
            W = (base.join(M[["DT_GR", "DT_GDc"]]).join(y.shift(-H).rename("t"))
                     .loc["2025-07-01":"2026-09-30"].dropna())
            tr = W.index < "2026-04-01"; te = ~tr
            filas.append(dict(pm=pm, H=H, entradas="—", modelo="Persistence",
                              **metrics(W.t[te].values, W.PM_lag0[te].values)))
            for nm, quitar in [("sin ΔT", ["DT_GR", "DT_GDc"]), ("ΔT Ronzón", ["DT_GDc"]),
                               ("ΔT Deva corregido", ["DT_GR"])]:
                X = W.drop(columns=["t"] + quitar)
                p = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                  random_state=0).fit(X[tr], W.t[tr]).predict(X[te])
                sc = StandardScaler().fit(X[tr])
                pl = LinearRegression().fit(sc.transform(X[tr]), W.t[tr]).predict(sc.transform(X[te]))
                for mn, pp in [("Gradient boosting", p), ("ARX", pl)]:
                    filas.append(dict(pm=pm, H=H, entradas=nm, modelo=mn,
                                      **metrics(W.t[te].values, pp)))
    pd.DataFrame(filas).round(3).to_csv(os.path.join(OUT, "gijon_deva_vs_ronzon.csv"), index=False)

print("Hecho. Resultados en", OUT)
