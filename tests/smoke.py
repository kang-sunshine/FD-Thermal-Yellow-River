"""Exercise published algorithms with synthetic inputs and without model fitting."""
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGES = ROOT / "pipeline" / "outputs"
V42 = STAGES / "V42_FULL_BASIN_RECOVERY_AND_ANALYSIS"

for folder in (ROOT, V42 / "references", V42 / "code", ROOT / "pipeline" / "reserved",
               STAGES / "JAG_A6_YEAR_SENSITIVITY" / "code"):
    sys.path.insert(0, str(folder))

from FD_P2_C_EVENT_INVENTORY import inventory
from plan_modis_from_actual_events_v42 import designs
from select_reserved_cells import select
from evaluate import B, MODELS, boot
import release_config


def check_anchors():
    start = pd.date_range("2010-01-01", periods=73, freq="5D")
    percentiles = np.full(73, 60.0)
    percentiles[33:41] = [35, 15, 16, 18, 25, 33, 45, 46]
    synthetic = pd.DataFrame({
        "site_id": "synthetic", "year": 2010, "pentad": np.arange(1, 74),
        "pentad_start": start, "sm_percentile": percentiles,
    })
    result = inventory(synthetic, "rzsm").iloc[0]
    assert result.t0_sustained_ge20 == start[37].strftime("%Y-%m-%d")
    assert result.tSM_sustained_ge40 == start[39].strftime("%Y-%m-%d")
    assert result.water_delay_interval_start_days == 10


def check_calendar():
    full = [25, 7, 20, 30]
    np.testing.assert_array_equal(designs(pd.Timestamp("2001-07-15")), full * 2 + [0] * 8)
    np.testing.assert_array_equal(designs(pd.Timestamp("2003-07-15")), full * 4)


def check_reservation_and_config(directory):
    paths = [directory / name for name in ("candidate.csv", "development.csv")]
    cells = pd.DataFrame({
        "site_id": [f"synthetic_{i}" for i in range(96)],
        "grid_x": np.arange(96), "grid_y": 0, "lat": 0.,
        "lon": np.arange(96) * 0.1, "sampling_seed": 1,
    })
    cells.to_csv(paths[0], index=False)
    cells.iloc[:12].to_csv(paths[1], index=False)
    with redirect_stdout(io.StringIO()):
        select(*paths, directory)
    result = pd.read_csv(directory / "FD_V34_GROUPS_36_FROZEN.csv")
    assert result.site_id.nunique() == 36
    assert result.groupby("group").size().to_dict() == {"BLIND12": 12, "DEV12": 12, "EXISTING12": 12}
    config = directory / "config.json"
    config.write_text(json.dumps({"inputs": {}, "acceptance_reference": {"smoke": 1.25}}), encoding="utf8")
    old = os.environ.get("FD_THERMAL_CONFIG")
    try:
        os.environ["FD_THERMAL_CONFIG"] = str(config)
        assert release_config.expected("smoke") == 1.25
        assert not release_config.has_value("basin_asset_id")
    finally:
        release_config._settings.cache_clear()
        if old is None:
            os.environ.pop("FD_THERMAL_CONFIG")
        else:
            os.environ["FD_THERMAL_CONFIG"] = old


def check_paired_bootstrap():
    observed = np.array([0., 1., 3., 4., 7., 8.])
    slopes = [0.5, 0.8, 0.6, 0.9]
    synthetic = pd.DataFrame({B: ["one"] * 3 + ["two"] * 3, "observed": observed})
    for name, slope in zip(MODELS, slopes):
        synthetic[name] = 1 + slope * observed
    blocks = ["one", "two"]
    draws = np.array([[0, 0], [1, 1], [1, 0]])
    result = boot(synthetic, blocks, draws)
    for row, indices in enumerate([[0, 1], *draws.tolist()]):
        frame = pd.concat([synthetic[synthetic[B] == blocks[i]] for i in indices])
        residual = {name: (frame[name] - frame.observed).pow(2).mean() for name in MODELS}
        variance = frame.observed.var(ddof=0)
        baseline_a, baseline_b, variant_a, variant_b = [1 - residual[n] / variance for n in MODELS]
        expected = (variant_b - variant_a) - (baseline_b - baseline_a)
        np.testing.assert_allclose(result["change_in_B_minus_A"][row, 0], expected, atol=1e-12, rtol=0)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="fd_thermal_smoke_") as temporary:
        check_anchors()
        check_calendar()
        check_reservation_and_config(Path(temporary))
        check_paired_bootstrap()
    print("PASS: synthetic anchors, observation calendar, grid reservation, local configuration and paired bootstrap.")

