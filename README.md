# Data-driven PM forecasting with valley–mountain thermal stability in Gijón (Spain)

Code accompanying the article:
> Domat M, González Plaza E, et al. (2027) *[título]*. Engineering with Computers. DOI: [pendiente]

## What this code does
Short-term (1–24 h) forecasting of hourly PM10 and PM2.5 at Gijón-Montevil and Santander
stations, using meteorological inputs and a thermal-stability indicator
ΔT = T_mountain − T_valley (ΔT > 0 means inversion). Five models are compared:
persistence, ARX (linear regression with lags), histogram gradient boosting, and two
feed-forward neural networks with 13 (ANN-13) and 20 (ANN-20) inputs.

## Repository structure
| File | Content |
|---|---|
| `src/pm_models.py` | Model definitions, input sets, training and evaluation (RMSE, skill vs persistence) |
| `src/run_article1.py` | Runs the five cases of the article and writes `tabla_resumen.csv` (Table 2) |
| `figures/make_figures.py` | Produces Figs. 1–6 from the CSV files in `figures/datos/` |

## Data
Hourly data are not included. Sources:
- Air quality: Asturias and Cantabria air quality networks
- Meteorology: AEMET OpenData (https://opendata.aemet.es)
- Low-cost nodes (Gijón, Monte Deva): available from the authors on request [o: Zenodo DOI]

Expected input: one hourly table in UTC with columns [listar columnas].
Low-cost node timestamps were recorded in local time and converted to UTC.

## How to run
```bash
pip install -r requirements.txt
python src/run_data.py --rapido          # quick test
python src/run_data.py                   # full run (Table 2, Deva comparison)
python figures/make_figures_fmt.py       # Figs. 1–6
```

## Data split
Training up to Oct 2024, validation Nov 2024–Oct 2025, test Nov 2025–Oct 2026.

## Reproducibility
Persistence, ARX and gradient boosting reproduce exactly. Neural network results
(mean of three seeds) can vary by about 1–2 % between machines due to floating-point
differences.

## License
MIT. Data are subject to the terms of their providers.

## Contact
Maida Domat Rodríguez, Universidad de Oviedo, [domatmaida@uniovi.es]