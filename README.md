# Can deep learning beat simple baselines at forecasting state-level PM2.5 in India?

**Question.** Given the previous five years of population-weighted PM2.5 and annual climate (temperature, precipitation, humidity, wind), how accurately can next year's PM2.5 be forecast for each Indian state and union territory? Does an LSTM (PyTorch) improve on simple baselines?

**Short answer: no, not at this scale.** On the 2018–2023 test period, a 3-year mean (RMSE 4.26 µg/m³) and persistence (4.46) beat both ridge regression (5.98) and the LSTM (5.58, mean of 5 seeds). Annual state-level PM2.5 is smooth, and the series are short: 26 years × 36 states. The learned models also extrapolated the pre-2017 rise into years when PM2.5 was falling.

![Forecast results](results/figure_forecast_results.png)

*Figure.* (a) Test-period RMSE for each model over 216 state-years (36 states/UTs × 2018–2023). Open red circles are the five LSTM runs with different random seeds, and the filled circle is their mean forecast. (b) Observed PM2.5 and test-period forecasts for Uttar Pradesh, an example state.

## Data

`data/state_year_pm25_climate_1998_2023.csv` has 936 rows (36 states/UTs × 1998–2023) and no missing values.

| Column | Meaning |
|---|---|
| `pm25` | Population-weighted annual mean PM2.5 (µg/m³), from the ACAG V6.GL.02.03 satellite-derived regional estimates for India (Atmospheric Composition Analysis Group, Washington University in St. Louis) |
| `temp_c`, `precip_mm`, `rh_pct`, `wind_ms` | Annual mean 2 m temperature (°C), total precipitation (mm), relative humidity (%) and 10 m wind speed (m/s) for each state, from NASA POWER |

*Climate source:* annual state means of 2 m temperature (T2M), precipitation, relative humidity (RH2M) and 10 m wind speed (WS10M) from the NASA POWER project (https://power.larc.nasa.gov), aggregated to states.

## Methods

- **Unit:** state-year. **Target:** PM2.5 in year *t+1*. **Input:** a 5-year window of PM2.5 and the four climate variables (precipitation log-transformed). Variables are standardised with training-period means and SDs only.
- **Chronological split by target year:** train 2003–2014 (432 windows), validation 2015–2017 (108), test 2018–2023 (216). No random splitting.
- **Baselines:** persistence (*t+1 = t*), 3-year mean, 5-year linear-trend extrapolation, and ridge regression on the flattened window (α chosen on validation from 0.1/1/10/100; selected α = 10).
- **LSTM:** 1 layer, 16 hidden units, dropout 0.2, Adam (lr 1e-3, weight decay 1e-4), batch 32, early stopping on validation loss (patience 30). Trained with 5 random seeds; the reported forecast is the mean of the five.

## Results (test period 2018–2023, µg/m³)

| Model | RMSE | MAE | RMSE excl. 2020 | RMSE vs persistence |
|---|---|---|---|---|
| Persistence | 4.46 | 3.41 | 4.49 | 0.0 % |
| 3-year mean | **4.26** | **3.09** | **3.87** | −4.6 % |
| Linear trend (5 y) | 5.15 | 3.74 | 5.23 | +15.5 % |
| Ridge (lags) | 5.98 | 4.63 | 5.53 | +34.0 % |
| LSTM (5-seed mean) | 5.58 | 4.24 | 5.25 | +25.0 % |

Single-seed LSTM test RMSE ranged from 5.44 to 6.01 (`results/lstm_seed_metrics.csv`). The LSTM had lower RMSE than ridge in 19 of 36 states (`results/state_test_rmse.csv`). These results were reproduced exactly on a second machine (Windows, PyTorch 2.15).

**Interpretation.** With about 20 training windows per state, the learned models fitted the long upward trend of 1998–2016 and kept forecasting high values after PM2.5 began to decline (panel b). Simple baselines adapt immediately to the latest level. This is a negative but informative result: deep learning needs either more temporal resolution (monthly or daily data), more spatial units (districts or grid cells), or both.

## Reproduce

```bash
pip install -r requirements.txt
python src/forecast_state_pm25.py
```

This takes about 30 seconds on a laptop CPU and rewrites all files in `results/`. Numbers can differ slightly across PyTorch versions and hardware.

## Repository structure

```
data/      state_year_pm25_climate_1998_2023.csv
src/       forecast_state_pm25.py   (full pipeline: data, baselines, LSTM, metrics, figure)
results/   test_metrics.csv, lstm_seed_metrics.csv, state_test_rmse.csv,
           test_predictions.csv, figure_forecast_results.png
```

## Limitations

- Annual state means hide within-state and seasonal variation.
- The test period includes 2020 (COVID-19 lockdowns), which is why RMSE is also reported without that year.
- No uncertainty intervals for forecasts yet.
- Forecasting only: no causal interpretation of the climate variables.

## Next steps

- District × month PM2.5 (e.g., ACAG monthly products, ERA5-Land climate), where deep learning has more data to learn from
- Quantile loss for prediction intervals
- Policy covariates, such as National Clean Air Programme (NCAP) status

## Data sources

- PM2.5: Atmospheric Composition Analysis Group (ACAG), Washington University in St. Louis, satellite-derived PM2.5, version V6.GL.02.03. https://sites.wustl.edu/acag/datasets/surface-pm2-5/
- Methods reference for the V6.GL product: Shen, S., et al. (2024). *ACS ES&T Air*. https://doi.org/10.1021/acsestair.3c00054
- Climate: NASA Langley Research Center POWER Project. https://power.larc.nasa.gov

## Author

Amjed Ali, PhD — AIIMS Gorakhpur, India · ORCID [0000-0002-0866-2346](https://orcid.org/0000-0002-0866-2346)

## License

Code: MIT (see `LICENSE`). Data remain under their original providers' terms.
