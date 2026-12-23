# Research workflow

Use a disposable run copy with authorized inputs. The following paths under `pipeline/outputs/` retain the original relative layout. Run a script with `python -B <path>` from the repository root unless its header specifies a separate invocation. Most stage scripts write into their own stage directories.

## Hydrology and thermal eligibility

1. Use the V40 Earth Engine exporter with the complete basin boundary. Intersect the native 0.1° ERA5-Land geographic grid (EPSG:4326) with the basin and retain the alignment check. Use the V42 receiver for authorized annual rasters and grid inputs. If reproducing the split 2016 export, the separate repair script preserves the two band ranges, and `V42_MERGE_AND_QC_2016.py --part1 <path> --part2 <path>` merges both parts and checks all pixel values before registration.
2. The detector in `V42_FULL_BASIN_RECOVERY_AND_ANALYSIS/references/FD_P2_C_EVENT_INVENTORY.py` computes 0–100 cm root-zone soil moisture from the 0–7, 7–28 and 28–100 cm layers with thickness weights 0.07, 0.21 and 0.72 (m³ m⁻³). Annual series contain 73 five-day periods on a 365-day calendar. Rank each period against the 2001–2020 distribution from the same site within ±2 pentads, excluding the target year when it is in the reference period.
3. `V42_RUN_FULL_BASIN.py` runs the census and its pilot consistency checks. The detector looks for a decline from above the 40th percentile to at most the 20th percentile within four pentads at a rate of at least five percentile points per pentad. The sustained termination anchor requires at least three consecutive pentads at or above the 20th percentile. The sustained recovery anchor requires two consecutive pentads at or above the 40th percentile, starting at or after termination. Thermal eligibility also applies the warm-season termination and duration criteria. The detector retains the first-exit date as a distinct field.
4. `pipeline/reserved/select_reserved_cells.py --all-sites <csv> --previous-development <csv> --output-dir <dir>` reproduces the outcome-blind pilot selection from an authorized candidate roster and previous development roster. The original seeded longitude-stratified procedure selects development candidates and chooses reserved cells by distance. Reserved cells remain in the hydrological geometry and their temperature labels are excluded from the thermal development and evaluation workflow.

## Thermal observations, references, and effects

- The V441 and V46 Earth Engine code reads Terra/Aqua Collection 6.1 data in their native grids. LST is converted to °C and local view time to decimal hours. Eligible native pixels contribute according to their geometric overlap area. The analysis requires at least 50% eligible overlap. It does not enforce common sub-grid elevation or land-cover composition between observations.
- The same thresholds apply to both platforms and time-of-day streams. In the initial data exports, masked QC flags were assigned zero only when raw LST and view time remained valid. The four two-bit QC fields, from least to most significant, must meet 0, 0, ≤1 and ≤1. Native HDF checks confirmed zero for the examined masked nighttime values. A sampled comparison of gridded records agreed with direct flag screening at Float32 precision. The independent checks did not trigger restoration. The initial masking mechanism and full-period false-admission rate remain undetermined. See Supplementary Method S3 and Table S7 for the exact scope.
- V47 indexes sources and preserves both `source_date` and `physical_date`. Aqua night uses source date +1 day. The other streams retain the source date. The seasonal anomaly subtracts the median for the same site, platform and overpass in a cyclic no-leap ±15-day window in 2001–2020. The target reference year is excluded where applicable. The baseline requires 30 eligible observations.
- The common recovery windows in physical days relative to the sustained soil moisture anchor are PRE (−30 to −6), POST1 (4 to 10), POST2 (11 to 30) and POST3 (31 to 60). The PRE window can intersect multiple hydrological stages. Keep stage assignments and platform/date pairing when reconstructing the measurements. E1 is the change in daytime seasonal LST anomaly from PRE to a recovery window. E2 subtracts the corresponding C0 contrast from the flash-drought daytime contrast. E3 uses temperature day/night observations on paired physical dates and contrasts diurnal-amplitude anomalies between PRE and POST.
- The V42 demand planner ranks non-event C0 candidates from scheduled observation opportunities without consulting LST. V49 reapplies the observed-data quotas and FD–C0 date checks to the selected reference and implements E2 sensitivity options. Use the same event, platform and relative-day criteria. Reuse of the same satellite observation across events does not turn it into independent observations.
- V48 and V49 generate spatial-block bootstrap estimates, with 200 km blocks for the primary inference and other block sizes for robustness. The paired analyses resample the same blocks for the quantities being contrasted. A2–A5 address the alternative PRE definition, required observation counts, cross-platform comparisons on common physical dates, and comparisons across common hydrological stages.

## Land-cover definitions

The eight cartographic categories in Figure 1b use the author-confirmed mapping of IGBP codes.

| Category | IGBP codes |
| --- | --- |
| Forest | 1–5 |
| Shrubland | 6–9 |
| Grassland | 10 |
| Wetland | 11 |
| Cropland | 12, 14 |
| Urban | 13 |
| Barren | 15, 16 |
| Water | 17 |

Analytical strata use event-year fractions of valid land-cover area. Forest combines 1–5, grassland uses 10, and cropland/natural vegetation mosaic combines 12 and 14. A cell enters other/mixed when it does not have exactly one of these named groups meeting the dominance threshold. The primary threshold is 50% and the robustness analysis uses 70%. The predictive models use previous-year land-cover covariates.

## Models and post-fit analysis

- V410 fits and summarizes the published GAMM formulation. It reports fitted-model quantities separately from out-of-sample LightGBM evaluation.
- V411 builds predictor sets, uses training-only preprocessing, and evaluates the formal Track A (P1) and Track B (P1 plus contemporaneous hydroclimatic conditions). Keep five spatial folds and the original development/evaluation design (2001–2020/2021–2024). E2 has an additional temporal eligibility cutoff and filters shared training/evaluation observations. Track B selects its own boosting iterations under the original procedure.
- V412 builds B0–B4 on the same evaluation events. B0 is P1, B1 adds temperature, B2 adds radiation, B3 adds temperature and radiation together, and B4 adds the remaining contemporaneous hydroclimatic group to B3. B4 uses the Track A iteration budget on the corresponding split. B4 and formal Track B have the same predictor set and use different rules for choosing the iteration budget.
- A6 audits original fits, pairwise model gains, prediction calibration and separation. A6-YEAR removes only `event_year` (141→140 and 157→156 predictors). It reuses targets, IDs, training-only preprocessing, categories, hyperparameters and the corresponding original iterations for forward temporal and spatial validation. The original and no-year gains and their difference are computed on the same events. All four predictions enter the same draw in the 1,000 paired 200 km spatial-block bootstrap. The intervals are pointwise 95%.

See [input preparation](inputs.md) for requirements and the [paper and code index](paper-index.md) for stage commands and scope.

