"""Rebuild frozen daily support using the read-only A2 loader and audit V48 records."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
A2 = ROOT / "A2_PRE_HYDROLOGICAL_STAGE_V10"
sys.path.insert(0, str(A2 / "code"))
from core_a2 import V48, V49, GEO, PLATFORMS, days, extract_stream, sha

DESIGN = json.loads((OUT / "A5_DESIGN_LOCK.json").read_text(encoding="utf-8"))
WINDOWS = DESIGN["phase_relative_days_inclusive"]
PHASES = list(WINDOWS)
POST = PHASES[1:]
ENDPOINTS = DESIGN["endpoint_scope"]
SEED = DESIGN["bootstrap"]["seed"]
B = DESIGN["bootstrap"]["draws"]
EPS = DESIGN["numeric_audit_tolerance_C"]
BLOCK = "block_200km"
KEY = ["event_id", "source"]
ID = ["event_id", "site_id", BLOCK]
REL = np.concatenate([np.arange(lo, hi + 1) for lo, hi in WINDOWS.values()])
SELECT = {k: (REL >= lo) & (REL <= hi) for k, (lo, hi) in WINDOWS.items()}
SHORT = dict(zip(PHASES, ["PRE", "POST1", "POST2", "POST3"]))
COUNTS = ["n_date", "n_day", "n_night", "n_raw_day", "n_raw_night", "n_raw_pair"]
MEANS = ["day", "night", "D"]
PAIR_FIELDS = ["event_id", "site_id", "phase", "relative_day", "physical_date",
               "day_source_date", "night_source_date", "day_anomaly_C", "night_anomaly_C", "D_C"]


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def parquet(name, df):
    df.to_parquet(OUT / f"{name}.parquet", index=False, compression="zstd")


def check(rows, name, actual, expected, condition=None):
    ok = actual == expected if condition is None else condition
    rows.append(dict(check=name, actual=actual, expected=expected, status="PASS" if ok else "FAIL"))
    if not ok:
        csv("A5_ACCEPTANCE_QC", rows)
        raise AssertionError(f"{name}: {actual} != {expected}")


def err(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return np.inf
    return float(np.abs(a - b)[np.isfinite(a)].max(initial=0))


def close(rows, name, a, b):
    error = err(a, b)
    check(rows, name, error, f"<= {EPS:g}", error <= EPS)


def locked_events(qc):
    p = V48 / "V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet"
    attrs = A2 / "A2_EVENT_CALENDAR_STAGE_COUNTS.parquet"
    ev = pd.read_parquet(attrs).sort_values("event_id").reset_index(drop=True)
    reg = pd.read_parquet(p, columns=["event_id", "site_id", "anchor", "next_frozen_onset",
                                     "priority_for_thermal", "pilot_group"])
    check(qc, "frozen roster", len(ev), _fd_config.expected("selected_events"), len(ev) == len(reg) == _fd_config.expected("selected_events"))
    reg = reg.set_index("event_id").loc[ev.event_id].reset_index()
    assert ev.event_id.is_unique and reg.priority_for_thermal.all() and not reg.pilot_group.eq("BLIND12").any()
    assert ev.site_id.equals(reg.site_id) and ev.tSM.eq(reg.anchor).all()
    ev["next_frozen_onset"] = reg.next_frozen_onset
    grid = pd.read_csv(GEO)
    check(qc, "geometric inventory", len(grid), _fd_config.expected("intersecting_cells"), len(grid) == _fd_config.expected("intersecting_cells") and grid.site_id.is_unique)
    gs = grid.set_index("site_id").loc[ev.site_id]
    assert gs.analysis_grid.all() and np.array_equal(gs[BLOCK], ev[BLOCK])
    return ev, grid


def mean(a, mask):
    n = mask.sum(axis=1)
    total = np.where(mask, a, 0).sum(axis=1, dtype=float)
    return np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)


def masks(mask):
    return (mask.astype(np.uint32) @ (np.uint32(1) << np.arange(mask.shape[1], dtype=np.uint32)))


def stage_arrays(day, night, raw_day, raw_night, endpoint, select):
    exclude = endpoint == "E1"
    d, n = day[:, select], night[:, select]
    d_ok, n_ok = np.isfinite(d), np.isfinite(n)
    rd, rn = raw_day[:, select], raw_night[:, select]
    valid = d_ok if exclude else d_ok & n_ok
    return dict(
        n_date=valid.sum(axis=1), n_day=d_ok.sum(axis=1), n_night=n_ok.sum(axis=1),
        n_raw_day=rd.sum(axis=1), n_raw_night=rn.sum(axis=1), n_raw_pair=(rd & rn).sum(axis=1),
        date_mask=masks(valid), day=mean(d, valid),
        night=np.nan if exclude else mean(n, valid),
        D=np.nan if exclude else mean(n-d, valid),
    )


def audit_pairs(src, ev, dates, day, night, qc):
    """Check all archived pairs using exact keys and supplied day/night integers in Float32 anomaly space."""
    keys = pd.Index(ev.event_id)
    rel_index = pd.Index(REL)
    offset = int(src == "AQUA")
    n_archive = 0
    for year in sorted(ev.year.unique()):
        p = V48 / f"event_chunks/{year}/{src}_ACTUAL_PHYSICAL_PAIRS.parquet"
        q = pd.read_parquet(p, columns=PAIR_FIELDS)
        if q.empty:
            continue
        x, y = keys.get_indexer(q.event_id), rel_index.get_indexer(q.relative_day)
        assert (x >= 0).all() and (y >= 0).all()
        expected_ph = np.select([SELECT[k][y] for k in PHASES], PHASES, default="")
        assert not q.duplicated(["event_id", "relative_day"]).any()
        assert np.array_equal(q.phase, expected_ph) and np.array_equal(ev.site_id.to_numpy()[x], q.site_id)
        assert np.array_equal(ev.year.to_numpy()[x], np.full(len(q), year))
        assert np.array_equal(days(q.physical_date), dates[x, y])
        assert np.array_equal(days(q.day_source_date), dates[x, y])
        assert np.array_equal(days(q.night_source_date) + offset, dates[x, y])
        assert np.array_equal(q.day_anomaly_C, day[x, y]) and np.array_equal(q.night_anomaly_C, night[x, y])
        assert np.array_equal(q.D_C, night[x, y] - day[x, y])
        n_archive += len(q)
    check(qc, src + " unique archived E3 dates and exact values", n_archive,
          int((np.isfinite(day) & np.isfinite(night)).sum()))


def rebuild(ev, qc):
    dates = days(ev.tSM)[:, None] + REL[None, :]
    no_control_dates = np.full((len(ev), 1), -10000, dtype=np.int32)
    frames, inputs = [], []
    input_columns = ["event_id", "site_id", "source", "phase", "variant", "pre_mean", "post_mean",
                     "n_pre", "n_post", "value", "paired_day_change", "paired_night_change"]
    frozen = {e: pd.read_parquet(V48 / f"V48_{e}_EVENT_LEVEL.parquet", columns=input_columns,
                                  filters=[("source", "in", list(PLATFORMS)),
                                           ("variant", "==", "MAIN_PHYSICAL_DAY")]) for e in ENDPOINTS}
    for src in PLATFORMS:
        arrays = []
        for per in ("day", "night"):
            print("Reading", src, per, flush=True)
            actual, raw, log = extract_stream(src, per, ev, dates, no_control_dates)
            arrays.append((actual[0].astype(float), raw[0]))
            inputs.extend(log)
        (day, raw_day), (night, raw_night) = arrays
        audit_pairs(src, ev, dates, day, night, qc)
        for endpoint in ENDPOINTS:
            base = ev[ID + ["tSM"]].assign(source=src, endpoint=endpoint)
            pre = stage_arrays(day, night, raw_day, raw_night, endpoint, SELECT[PHASES[0]])
            for phase in POST:
                post = stage_arrays(day, night, raw_day, raw_night, endpoint, SELECT[phase])
                q = base.assign(phase=phase)
                for prefix, stage in [("pre", pre), ("post", post)]:
                    q = q.assign(**{f"{prefix}_{k}": v for k, v in stage.items()})
                q["supported"] = (q.pre_n_date > 0) & (q.post_n_date > 0)
                for k in MEANS:
                    q[k + "_change_C"] = (q[f"post_{k}"] - q[f"pre_{k}"]).where(q.supported)
                k = "day" if endpoint == "E1" else "D"
                q["value_C"] = q[k + "_change_C"]
                official = frozen[endpoint]
                official = official[official.source.eq(src) & official.phase.eq(phase)].set_index("event_id")
                assert len(official) == len(ev) and official.index.is_unique
                official = official.loc[ev.event_id]
                assert np.array_equal(official.site_id, q.site_id)
                tag = f"{endpoint} {src} {phase}"
                assert np.array_equal(official.n_pre, q.pre_n_date) and np.array_equal(official.n_post, q.post_n_date)
                close(qc, tag + " PRE and POST means and EP value", q[[f"pre_{k}", f"post_{k}", "value_C"]],
                      official[["pre_mean", "post_mean", "value"]])
                if endpoint == "E3":
                    close(qc, tag + " paired component changes", q[["day_change_C", "night_change_C"]],
                          official[["paired_day_change", "paired_night_change"]])
                for col in ("pre", "post"):
                    q[f"{col}_n_date"] = q[f"{col}_n_date"].astype("uint8")
                    for name in COUNTS[1:]:
                        q[f"{col}_{name}"] = q[f"{col}_{name}"].astype("uint8")
                frames.append(q)
    csv("A5_PARTITION_READ_LOG", inputs)
    return pd.concat(frames, ignore_index=True)
