"""
pm_models.py — Modelos de predicción horaria de PM (artículo 1, CMN 2026).

Este módulo construye las variables de entrada, entrena los cinco modelos del
artículo y calcula las métricas sobre el periodo de test:

    Persistencia                  -> referencia (el valor actual se repite H horas)
    ARX (refined inputs)          -> regresión lineal (OLS) con retardos de PM
    Gradient boosting             -> HistGradientBoostingRegressor de scikit-learn
    ANN original                  -> en el artículo, ANN-13 (red del CMN 2026)
    ANN refined                   -> en el artículo, ANN-20 (red ampliada)

Los nombres internos ("ANN original", "ANN refined") se mantienen para que los
ficheros de resultados ya generados sigan siendo reproducibles.

Partición cronológica (sin mezclar años):
    entrenamiento  2020 – octubre 2024
    validación     noviembre 2024 – octubre 2025
    test           noviembre 2025 – octubre 2026

Convención de la tabla horaria M (master_hourly.pkl):
    <sitio>_T, _RH, _WS, _WD, _PCP, _P  -> variables meteorológicas por estación
    DT_*                                -> diferencia valle − montaña (convenio
                                           antiguo; en el artículo ΔT = montaña − valle)
"""
import numpy as np, pandas as pd, time
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor


# ---------------------------------------------------------------------------
# Variables meteorológicas y de calendario
# ---------------------------------------------------------------------------
def met_feats(M, p, extra=()):
    """Devuelve las entradas meteorológicas y de calendario de la estación p.

    M     : tabla horaria con índice de fechas (UTC).
    p     : prefijo de la estación (p. ej. 'GIJ' o 'SAN').
    extra : columnas adicionales de M que se añaden tal cual
            (radiación, ΔT, temperatura de montaña).
    """
    F = pd.DataFrame(index=M.index)
    # Temperatura, humedad relativa y velocidad del viento.
    F['T'] = M[f'{p}_T']; F['RH'] = M[f'{p}_RH']; F['WS'] = M[f'{p}_WS']

    # La dirección del viento es circular (359° está junto a 0°), así que se
    # codifica con seno y coseno. Con calma (sin dirección y velocidad 0)
    # ambas componentes se ponen a 0, para no inventar una dirección.
    wd = np.deg2rad(M[f'{p}_WD']); calm = M[f'{p}_WD'].isna() & (M[f'{p}_WS'] == 0)
    F['WD_sin'] = np.where(calm, 0.0, np.sin(wd)); F['WD_cos'] = np.where(calm, 0.0, np.cos(wd))

    # Precipitación: un hueco en la fuente es inapreciable (-3) o no registrado,
    # y se toma como 0. Se usa la lluvia de la hora y la acumulada en 24 h
    # (efecto de lavado del PM).
    rain = M[f'{p}_PCP'].fillna(0.0)
    F['Rain'] = rain; F['Rain_24h'] = rain.rolling(24, min_periods=1).sum()

    # Presión, si la estación la mide (si no, la columna queda vacía y se
    # elimina después en make_sets).
    F['P'] = M[f'{p}_P'] if f'{p}_P' in M else np.nan

    # Hora del día y día del año, también como variables circulares.
    h = M.index.hour; F['hour_sin'] = np.sin(2*np.pi*h/24); F['hour_cos'] = np.cos(2*np.pi*h/24)
    # Fin de semana (sábado o domingo = 1); no incluye festivos.
    F['weekend'] = (M.index.dayofweek >= 5).astype(int)
    mo = M.index.dayofyear; F['doy_sin'] = np.sin(2*np.pi*mo/365.25); F['doy_cos'] = np.cos(2*np.pi*mo/365.25)

    for c in extra: F[c] = M[c]
    return F


# ---------------------------------------------------------------------------
# Métricas de error
# ---------------------------------------------------------------------------
def metrics(yt, yp):
    """Métricas de una predicción yp frente a la observación yt.

    RMSE, MAE : errores en µg m⁻³.
    R2        : coeficiente de determinación (1 − SSE/SST).
    r         : correlación de Pearson.
    NSD       : desviación típica normalizada (σ_pred / σ_obs); < 1 indica que
                el modelo suaviza los picos.
    EN        : distancia normalizada al punto de referencia del diagrama de
                Taylor, sqrt(1 + NSD² − 2·NSD·r); 0 = predicción perfecta.
    El skill score frente a la persistencia (SS = 1 − RMSE/RMSE_pers) se
    calcula después, a partir de estas filas.
    """
    e = yp - yt; R = np.corrcoef(yt, yp)[0, 1]; nsd = yp.std()/yt.std()
    return dict(RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(abs(e)),
                R2=1 - np.sum(e**2)/np.sum((yt - yt.mean())**2),
                r=R, NSD=nsd, EN=np.sqrt(1 + nsd**2 - 2*nsd*R))


# ---------------------------------------------------------------------------
# Red neuronal con parada temprana
# ---------------------------------------------------------------------------
def fit_ann(Xtr, ytr, Xva, yva, seed, hidden=(15, 15, 15), lr=1e-3, alpha=1e-4, max_ep=300, pat=25):
    """Entrena un perceptrón multicapa con parada temprana sobre validación.

    Arquitectura por defecto: 3 capas ocultas de 15 neuronas, ReLU, Adam,
    regularización L2 alpha y lotes de 256 muestras.

    MLPRegressor no permite parar según un conjunto de validación externo, así
    que se entrena época a época (max_iter=1 con warm_start=True). Tras cada
    época se calcula el RMSE de validación y se guardan los pesos si mejora.
    Si no mejora durante `pat` épocas seguidas, se para y se recuperan los
    mejores pesos.
    """
    m = MLPRegressor(hidden_layer_sizes=hidden, activation='relu', solver='adam', alpha=alpha,
                     learning_rate_init=lr, batch_size=256, max_iter=1, warm_start=True,
                     random_state=seed)
    best = (np.inf, None, None); bad = 0          # (mejor RMSE, pesos, sesgos); épocas sin mejora
    for ep in range(max_ep):
        m.fit(Xtr, ytr)                            # una época más
        v = np.sqrt(np.mean((m.predict(Xva) - yva)**2))
        if v < best[0] - 1e-4:                     # mejora mínima exigida
            best = (v, [w.copy() for w in m.coefs_], [b.copy() for b in m.intercepts_]); bad = 0
        else:
            bad += 1
        if bad >= pat: break
    m.coefs_, m.intercepts_ = best[1], best[2]    # vuelve a los mejores pesos
    return m


# ---------------------------------------------------------------------------
# Conjuntos de datos para un horizonte H
# ---------------------------------------------------------------------------
def make_sets(M, pm, site, H, dt, mtn, rad, lags=(0, 1, 2, 23)):
    """Construye la tabla de entradas y objetivo para predecir pm a H horas.

    pm   : columna de PM que se predice.
    site : prefijo de la estación meteorológica del valle.
    H    : horizonte de predicción en horas.
    dt   : columna de ΔT valle–montaña.
    mtn  : prefijo de la estación de montaña (se usa su temperatura).
    rad  : columna de radiación (o None).
    lags : retardos de PM para los modelos "refined" (ARX, boosting, ANN-20):
           k = 0, 1, 2 recogen la inercia de las últimas horas; k = 23, el
           ciclo diario (la misma hora del día anterior, respecto a t + 1).

    Hay dos juegos de entradas, que se distinguen por el prefijo:
      r_ : entradas ampliadas (ARX, gradient boosting y ANN-20).
      o_ : entradas de la red original del CMN 2026 (ANN-13): T valle,
           T montaña, ΔT, HR, viento, dirección y PM de las 7 últimas horas
           (6 variables + 7 retardos = 13 entradas).
    """
    y = M[pm]

    # Entradas ampliadas: meteorología + extras + retardos de PM.
    Fm = met_feats(M, site, extra=[c for c in [rad, dt, f'{mtn}_T'] if c])
    for k in lags: Fm[f'PM_lag{k}'] = y.shift(k)

    # Objetivo: el PM H horas después de la hora de emisión t.
    tgt = y.shift(-H)

    # Entradas de la red original. La dirección del viento va en grados, sin
    # seno/coseno, como en la versión del congreso; con calma se pone a 0.
    Fo = pd.DataFrame({'Tv': M[f'{site}_T'], 'Tm': M[f'{mtn}_T'], 'dT': M[dt],
                       'RH': M[f'{site}_RH'], 'WS': M[f'{site}_WS'],
                       'WD': M[f'{site}_WD'].where(~(M[f'{site}_WD'].isna() & (M[f'{site}_WS'] == 0)), 0.0)})
    for k in range(7): Fo[f'l{k}'] = y.shift(k)

    # 'pers' es el PM en t, que hace de predicción por persistencia.
    D = pd.concat([Fm.add_prefix('r_'), Fo.add_prefix('o_'), tgt.rename('target'), y.rename('pers')], axis=1)

    # Se quitan las columnas con más de un 50 % de huecos (p. ej. la presión
    # donde no se mide) y después las filas con algún hueco. Así todos los
    # modelos se evalúan exactamente sobre las mismas horas.
    D = D.drop(columns=[c for c in D.columns if D[c].isna().mean() > 0.5]).dropna()

    # Partición cronológica.
    tr = D.index < '2024-11-01'
    va = (D.index >= '2024-11-01') & (D.index < '2025-11-01')
    te = D.index >= '2025-11-01'
    return D, tr, va, te


# ---------------------------------------------------------------------------
# Entrenamiento y evaluación de todos los modelos en una estación
# ---------------------------------------------------------------------------
def run_site(M, pm, site, dt, mtn, rad, label, horizons=(1, 3, 6, 12, 24), seeds=(0, 1, 2)):
    """Entrena y evalúa los cinco modelos para cada horizonte.

    Devuelve:
      rows  : DataFrame con las métricas de test por modelo, horizonte y
              semilla (seed = −1 en los modelos deterministas), con el número
              de horas de test y el tiempo de ajuste en segundos.
      preds : diccionario {H: DataFrame} con las predicciones de test de cada
              modelo y la observación, para figuras y análisis posteriores.
    """
    rows = []; preds = {}
    for H in horizons:
        t0 = time.time()
        D, tr, va, te = make_sets(M, pm, site, H, dt, mtn, rad)
        rc = [c for c in D.columns if c.startswith('r_')]   # entradas ampliadas
        oc = [c for c in D.columns if c.startswith('o_')]   # entradas de ANN-13
        yt = D.target.values; P = {}

        # 1) Persistencia: no se entrena.
        P['Persistence'] = D.pers.values[te]

        # Estandarización (media 0, desviación 1) ajustada SOLO con el
        # entrenamiento, para no filtrar información del futuro.
        sc = StandardScaler().fit(D.loc[tr, rc]); Xr = sc.transform(D[rc])

        # 2) ARX: regresión lineal sobre entrenamiento + validación (no tiene
        #    hiperparámetros que ajustar, así que no necesita validación).
        TT = {}; t1 = time.time()
        P['ARX (refined inputs)'] = LinearRegression().fit(Xr[tr | va], yt[tr | va]).predict(Xr[te])
        TT['ARX (refined inputs)'] = time.time() - t1

        # 3) Gradient boosting: hiperparámetros fijos (600 árboles, tasa 0,05,
        #    31 hojas), sin parada temprana, entrenado sobre entrenamiento +
        #    validación. Los árboles no necesitan escalado: usa D sin estandarizar.
        t1 = time.time()
        hgb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                            early_stopping=False, random_state=0).fit(D.loc[tr | va, rc], yt[tr | va])
        P['Gradient boosting'] = hgb.predict(D.loc[te, rc]); TT['Gradient boosting'] = time.time() - t1

        # 4) y 5) Redes neuronales.
        # ANN-13 usa escalado min–max como en la versión del congreso. Nota:
        # aquí el mínimo y el máximo se toman de toda la tabla (incluido el
        # test), igual que en la implementación original; ANN-20 usa el
        # escalado de solo entrenamiento.
        Xo = D[oc].values; Xo = (Xo - Xo.min(0))/(Xo.max(0) - Xo.min(0))
        for nm, X in [('ANN original', Xo), ('ANN refined', Xr)]:
            # Se entrena con varias semillas porque la inicialización aleatoria
            # cambia el resultado. Las predicciones negativas se recortan a 0.
            # La validación se usa solo para la parada temprana.
            t1 = time.time()
            ps = [np.maximum(fit_ann(X[tr], yt[tr], X[va], yt[va], s).predict(X[te]), 0) for s in seeds]
            TT[nm] = (time.time() - t1)/len(seeds)   # tiempo medio por semilla
            # Una fila de métricas por semilla (para dar media y dispersión)...
            for s, p in zip(seeds, ps):
                rows.append(dict(site=label, pm=pm, H=H, model=nm, seed=s, n_test=te.sum(),
                                 fit_s=TT[nm], **metrics(yt[te], p)))
            # ...y la media de las semillas como predicción del conjunto.
            P[nm] = np.mean(ps, axis=0)

        # Métricas de los modelos deterministas (una sola fila, seed = −1).
        for nm in ['Persistence', 'ARX (refined inputs)', 'Gradient boosting']:
            rows.append(dict(site=label, pm=pm, H=H, model=nm, seed=-1, n_test=te.sum(),
                             fit_s=TT.get(nm, 0.0), **metrics(yt[te], P[nm])))

        # Predicciones de test de todos los modelos junto a la observación.
        preds[H] = pd.DataFrame(P, index=D.index[te]).assign(obs=yt[te])
        print(label, pm, 'H', H, 'n_tr', tr.sum(), 'n_te', te.sum(), round(time.time() - t0), 's', flush=True)
    return pd.DataFrame(rows), preds
