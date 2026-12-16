# DFMC Hourly Weather Reference Study

This is an imported historical result comparing ten-hour dead fuel moisture predictions at California RAWS stations across fifteen fire-weather episodes. The archive holds the predictions but not what the producer would need to run again; no weather or satellite input was read again, and the digests in the record are those of archive files rather than of the original sources (the `gridmet` entry carries the digest of the predictions file, and the satellite features have no source card).

Three contracts are evaluated:
- `contract_hourly_vs_daily.json`: hourly HRRR weather against daily gridMET weather (same model type).
- `contract_goes_vs_base.json`: GOES satellite features added to the hourly HRRR model against none.
- `contract_goes_vs_shuffled.json`: real GOES features against the same features shuffled across days.

## Inputs
Read-only files from `w5_decisive_tests/dfmc_hourly_weather` in the research archive (`FIRE_ARCHIVE`): `data/loeo_predictions_hourly_hrrr.csv.gz`, `data/hrrr_f01_hourly.csv.gz` (hash only), and `run_dfmc_hourly_weather.py` (hash only). Nothing is fitted, tuned, or downloaded.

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
- `EXPLORATORY`: declared after the archived predictions existed; does not confirm a pre-registered hypothesis.
- `HINDCAST`: retrospective over past fire-weather episodes, not live operational forecasting.
- `NO_LEAK_TEST`: `split.label_canary` is exempted because the archive lacks the fitting inputs needed to rerun on altered labels.
