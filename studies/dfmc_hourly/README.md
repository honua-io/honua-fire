# DFMC Hourly Weather Reference Study

Three contracts compare ten-hour dead fuel moisture predictions at California RAWS stations across fifteen fire-weather episodes:
- `contract_hourly_vs_daily.json`: hourly HRRR weather against daily gridMET weather (same model type).
- `contract_goes_vs_base.json`: GOES satellite features added to the hourly HRRR model against none.
- `contract_goes_vs_shuffled.json`: real GOES features against the same features shuffled across days.

## Inputs
Read-only files from `w5_decisive_tests/dfmc_hourly_weather` in the research archive (`FIRE_ARCHIVE`):
`data/loeo_predictions_hourly_hrrr.csv.gz`, `data/hrrr_f01_hourly.csv.gz` (hash only), and `run_dfmc_hourly_weather.py` (hash only). Nothing is fitted, tuned, or downloaded.

## Build and Evaluate
Copy one contract file into an empty workspace directory `WS`, then run:
```sh
python studies/dfmc_hourly/build.py "$FIRE_ARCHIVE/w5_decisive_tests/dfmc_hourly_weather" "$WS"
honua-fire --workspace "$WS" declare contract_hourly_vs_daily.json
honua-fire --workspace "$WS" check-fit contract_hourly_vs_daily.json plan.json
honua-fire --workspace "$WS" check-run contract_hourly_vs_daily.json record.json predictions.parquet --enrolment enrolment.parquet
honua-fire --workspace "$WS" evaluate contract_hourly_vs_daily.json record.json predictions.parquet --enrolment enrolment.parquet --truth truth.parquet
honua-fire --workspace "$WS" bundle contract_hourly_vs_daily.json record.json predictions.parquet --enrolment enrolment.parquet --truth truth.parquet --out study.firebundle
honua-fire --workspace "$WS" replay study.firebundle
honua-fire --workspace "$WS" report study.firebundle report.md
honua-fire --workspace "$WS" check-report report.md study.firebundle
```

## Stamps on Every Claim
- `EXPLORATORY`: the contracts were declared after the archived predictions existed; claims do not confirm a pre-registered hypothesis.
- `HINDCAST`: evaluation is retrospective over past fire-weather episodes, not live operational forecasting.
- `NO_LEAK_TEST`: `split.label_canary` is exempted because the archive lacks the fitting inputs needed to rerun the producer on altered labels.
