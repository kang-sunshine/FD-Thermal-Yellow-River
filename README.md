# FD-Thermal-Yellow-River

Research code and workflow documentation for *Multi-overpass thermal remote sensing reveals asymmetric day–night responses following soil moisture recovery from flash droughts*.

The workflow identifies flash droughts and hydrological recovery from ERA5-Land root-zone soil moisture, processes MODIS temperature and land cover on the native ERA5-Land grid, compares event and matched non-event windows, and evaluates hydroclimatic models. The code covers the formal Track A and Track B comparisons, matched-capacity B0–B4 analysis, and the sensitivity to the explicit event-year predictor.

## Quick start

Use Python 3.9.25 in an isolated environment. Install the analysis dependencies and run a smoke test with synthetic inputs.

```sh
python -m venv .venv
# Activate .venv using the command appropriate to your shell.
python -m pip install -r requirements.txt
python -B tests/smoke.py
python -B pipeline/outputs/JAG_A6_YEAR_SENSITIVITY/code/run_all.py --help
```

Google Earth Engine JavaScript runs in the Earth Engine Code Editor. The exporter templates require explicit local configuration and task enablement. Node.js can check JavaScript syntax without Earth Engine access. Native HDF inspection additionally requires pyhdf with HDF4 support or the HDF4 system library supported by the reader.

## Run a study stage

1. Read the [workflow](docs/workflow.md) and identify the upstream artifacts for the stage.
2. Acquire ERA5-Land through the Copernicus Climate Data Store or the documented Earth Engine collections. Retrieve MODIS Collection 6.1 through Earth Engine or NASA LP DAAC for native granules. Obtain a basin boundary and any study-specific inputs through independently authorized channels.
3. Copy `config.example.json` to `config.local.json` and supply only the values required by the stage. The code keeps its relative directory layout under `pipeline/`. In a separate run copy, place authorized inputs in the paths described in [input preparation](docs/inputs.md).
4. Use the entry points in the [paper and code index](docs/paper-index.md). Keep outputs and local configuration outside any Git staging operation.

The repository contains code, configuration templates, and documentation. Exact reproduction of manuscript values requires the study's original upstream datasets, intermediate records, and, for some analyses, accepted model artifacts and verification references. The derived event catalogue, C0 references, spatial inputs, predictions, fitted models, and plotting data are absent. The [paper and code index](docs/paper-index.md) describes coverage and gaps.

