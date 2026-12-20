# DFMC Forecast Study Producer

This study asks how well a weather forecast, driven through a ten-hour fuel moisture drying model, predicts station ten-hour fuel stick readings two to five days ahead. This directory contains only the producer (`produce.py`), which turns saved weather forecast tables into a `PredictionSet` and `RunRecord`. It fetches nothing, launches no model, and runs no evaluation; contracts are supplied separately.

## Inputs

`raw_forecasts(folder, arms, offset_pct)` reads a folder containing:

- `enrolment.parquet`: study enrolment (`unit_id` of the form `raws:<station>@<YYYYMMDDTHHMMZ>/f<lead>`, `cluster_id` of the form `week:<YYYY-MM-DD>` on the UTC Monday holding `valid_at`).
- `starts.parquet`: station start observations (`station`, `init_at`, `lat`, `lon`, `stick_pct`, `t_c`, `rh_pct`).
- `weather_<arm>.parquet`: six-hourly forecast marks (`station`, `init_at`, `lead_hours`, `t2m_k`, `d2m_k`) for each requested arm in `FORECAST_ARMS` (`aifs`, `gfs`).

Nothing missing is filled, skipped, clipped, or replaced; any missing file, column, mark, or start is refused with `ValueError`.

## Producer Steps

1. `raw_forecasts` linearly interpolates six-hourly marks to hourly temperature and relative humidity (`hourly`), capping dewpoint at the air temperature before computing relative humidity, steps ten-hour fuel moisture hour by hour with `honua_fire.physics` (`drive`), and records uncorrected values alongside `persistence` without reading any truth table. Each station start is driven once for all of its leads.
2. `produce` takes the `Raw` output and a `TruthSet`, computes weekly mean errors over `training_weeks` (weeks whose Monday is more than seven days from the scored week's Monday), subtracts the plain mean of those weekly errors from forecast arms only, and returns `(RunRecord, PredictionSet)`.
