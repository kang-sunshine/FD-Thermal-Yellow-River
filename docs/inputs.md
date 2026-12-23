# Input preparation

## Original products and external assets

| Input | Coverage and units | Preparation |
| --- | --- | --- |
| ERA5-Land soil water, temperature and precipitation | 2001–2024 event years and 2001–2020 baseline. Soil water in m³ m⁻³, 2 m temperature in °C after conversion and precipitation in mm. | Obtain ERA5-Land from the Copernicus Climate Data Store or use `ECMWF/ERA5_LAND/DAILY_AGGR` in Earth Engine. Retain the native EPSG:4326 alignment. Daily hydrological exports produce annual pentad GeoTIFFs with named bands and validity counts. |
| ERA5-Land meteorological covariates | Daily variables include temperature in °C, VPD in kPa, precipitation in mm and radiation as a daily mean flux in W m⁻². | V46 uses the `DAILY_AGGR` and `HOURLY` collections as applicable. Keep the original VPD mode and the units given in the exporter. |
| MOD11A1 and MYD11A1.061 | Daily nominal 1 km LST, QC and local view times. Main observation period 2001–2024. The supplementary winter and January–February 2025 exports cover recovery-window tails. Aqua starts on 4 July 2002 in this design. | Access `MODIS/061/MOD11A1` and `MODIS/061/MYD11A1` in Earth Engine or retrieve Collection 6.1 HDF4 granules via NASA LP DAAC for point-level native checks. V441 and V46 write named-band GeoTIFFs. |
| MCD12Q1.061 | Annual 500 m IGBP composition. For event-year strata use the corresponding annual product and for predictors use the preceding year under the original availability rules. | Use `MODIS/061/MCD12Q1` in Earth Engine or retrieve via NASA LP DAAC. Preserve valid-class overlap area and class fractions before assigning groups. |
| Boundary, previous grid records and pilot inputs | Basin geometry in EPSG:4326 and native grid keys. Pilot inputs include an authorized candidate roster, earlier development roster, original hydrology records and event replay references. | Bring your own authorized basin asset and corresponding exported GeoJSON, grid CSV and pilot inputs. Upload the boundary to your own Earth Engine project. A replacement boundary or pilot roster would constitute a different input configuration. |

## Local settings and paths

Set `FD_THERMAL_CONFIG` to an absolute JSON path or place `config.local.json` next to `config.example.json`. Relative paths are resolved from the repository root. Null indicates a missing value. `inputs.hydrology_archive` is the authorized annual hydrology ZIP and `inputs.raster_archive_directory` is the directory of authorized MODIS and driver ZIPs. `inputs.basin_asset_id` allows the local V42 receiver to check the boundary metadata. The `acceptance_reference` keys are original-result checkpoints used by specific scripts. Fill the keys required by the selected procedure using corresponding authorized reference outputs. Count keys are integers. Numeric comparisons use the original tolerance and the full precision expected in each check.

Earth Engine settings are separate from Python settings. Use a local Code Editor copy and supply the caller's asset ID for V40, V441 and V46. V40 additionally requires the authorized pilot grid keys and expected geometry count. The split 2016 repair requires the original export bounds. Supply those only in the untracked Code Editor work. Enable task creation only for a run you intend to perform.

The original relative workflow root corresponds to `pipeline/`. Use an isolated run copy with these input locations and the original file schemas.

| Stage | Required records and formats |
| --- | --- |
| V42 hydrology | `pipeline/outputs/V40_FULL_BASIN_HYDROLOGY/V40_FULL_BASIN_GRID_MANIFEST.csv` and the V42 annual ZIP, containing the exported grid CSV, geometry GeoJSON and annual named-band rasters. Apply the separate 2016 lossless merge if the two split GeoTIFFs are the inputs. The pilot replay reads its original `pipeline/data/reference/` event and pentad CSVs. The raster inventory and QC tables identify accepted sources. |
| Reservation | Two local CSVs. The candidate schema contains `site_id, grid_x, grid_y, lon, lat, sampling_seed`. The previous development CSV must supply `site_id, lon, lat`. Outputs are separate group rosters, keyed by site. |
| V47 observations | Original-style export ZIPs, the V42 accepted event and grid tables, and the prior export checks referenced by the stage. The observation key is `site_id, source, source_date, period, variable`. Indexed Parquet and temporary array partitions retain physical dates, temperature, coverage, provenance flags and eligibility. |
| V48/V49 effects | V47 accepted partitions and event-day tables, grid/land cover, V42 C0 schedule and keys, plus the relevant source and calendar gates. Effect records carry `event_id, site_id`, response, recovery window and platform. Results use CSV and Parquet, with NumPy archives for bootstrap draws where used. |
| V410–V412 and A2–A6 | Prior-stage effect and driver inputs, event feature matrices and response components; original model, preprocessor and fold layout where a script reads or replays a prior fit. Markdown reports, CSV statistics, Parquet event tables, JSON, NumPy and joblib files are products of the original workflow. Inspect the stage constants and file readers for the exact dependency path. |
| Figures 3–12 | Compatible figure-data directory or ZIP arranged as specified by each renderer; some maps also accept an authorized basin file. Run `--help` per figure to see the input and output flags. The optional reference checks use the external values above. |

## Event-year sensitivity dependencies

Place the following under `pipeline/outputs/` in an isolated run copy. Use mutually consistent inputs. These are dependencies on study artifacts that this code package does not supply.

- `A6_MODEL_DIAGNOSTICS_V10/`: `A6_INPUT_SHA256.csv`, `A6_ACCEPTANCE_QC.csv`, `A6_ACTUAL_MODEL_CONFIGURATIONS.csv`, `A6_EVENT_PREDICTION_DIAGNOSTICS.parquet`, `A6_EVENT_THERMAL_COMPONENTS.parquet`, `A6_MODEL_BASELINE_REPRODUCTION.csv`, `A6_PAIRED_TRACK_BOOTSTRAP_DRAWS.parquet`, and `A6_PAIRED_TRACK_INCREMENTS.csv`.
- The same A6 folder also supplies `A6_TRAIN_TEST_LEAKAGE_AUDIT.csv`, `A6_LEAKAGE_EXCEPTION_INDEX.csv`, `A6_SHARED_SITE_DAY_DIFFERENT_PLATFORM_KEYS.csv`, and `A6_ROLLING_VALIDATION_REPLAY.csv` for separation and exact consistency checks.
- `V411_MODEL_OPTIMIZATION/`: `V411_EVENT_PHYSICAL_FEATURES.parquet`, `V411_TRACK_B_PROCESS_FEATURES.parquet`, `V411_FEATURE_SETS.json`, the original `performance_bootstrap/*_block_draws.npz`, and `models/<endpoint>/<scope>_<fold>/A_P1_LGB/` and `B_P1_LGB/` with `evaluation.json`, `split_ids.parquet`, `predictions.parquet`, `preprocessor.joblib`, and `model.txt`. Endpoint is E1, E2 or E3. Fold is FORWARD under `temporal_reused` and 1–5 under `spatial`.
- `V412_HYDROCLIMATIC_INFORMATION_DECOMPOSITION/`: `V412_GROUP_COLUMNS.json` and original `frozen_splits/<endpoint>/<scope>_<fold>.parquet`.
- All other files named by the original A6 SHA-256 inventory, including upstream GAMM and B0–B4 artifacts. Separation checks also read the original observation-level stage files referenced by `leakage_a6.py`. For original Python files covered by SHA-256 entries, optionally point `inputs.frozen_code_evidence_root` at a separately retained original outputs directory with paths relative to the A6 inventory. Data paths continue to resolve under `pipeline/outputs/`; each original size and hash comparison still applies.

Use trusted serialized inputs only. Run A6-YEAR with LightGBM 4.6.0 and Python assertions enabled. Use the individual step entry points after checking all inputs, or run `pipeline/outputs/JAG_A6_YEAR_SENSITIVITY/code/run_all.py` for the scientific steps. The launcher can fit models and writes into its sensitivity stage directory. Tests with synthetic inputs do not use those stages for fitting.

