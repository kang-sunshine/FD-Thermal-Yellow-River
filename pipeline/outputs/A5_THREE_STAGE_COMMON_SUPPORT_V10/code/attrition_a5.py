"""Distinguish catalogue availability, raw QA50 and corrected anomaly support."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from stats_a5 import *
from core_a2 import PHASE as V47_PHASE


def catalogue(src, period):
    result = []
    for year in range(2001, 2026):
        p = V47_PHASE / f"source_index/{year}/{src}_{period}.npz"
        with np.load(p) as a:
            result.extend(a["dates"][a["present"]].astype("datetime64[D]"))
    offset = np.timedelta64(int(src == "AQUA" and period == "night"), "D")
    return np.unique(result) + offset


def unavailable(q, prefix, phase, possible):
    lo, hi = WINDOWS[phase]
    dates = q.tSM.to_numpy(dtype="datetime64[D]")[:,None] + np.arange(lo, hi + 1).astype("timedelta64[D]")
    product = np.isin(dates, possible).sum(axis=1)
    raw_day = q[f"{prefix}_n_raw_day"].to_numpy()
    raw_night = q[f"{prefix}_n_raw_night"].to_numpy()
    raw_pair = q[f"{prefix}_n_raw_pair"].to_numpy()
    finite_day = q[f"{prefix}_n_day"].to_numpy()
    finite_night = q[f"{prefix}_n_night"].to_numpy()
    actual = q[f"{prefix}_n_date"].to_numpy()
    assert (actual <= product).all()
    flags = [actual > 0, dates[:,-1] < possible[0], product == 0]
    labels = ["SUPPORTED", "BEFORE_FIRST_CATALOGUE_DATE", "NO_CATALOGUE_DATE_IN_WINDOW"]
    if q.endpoint.iloc[0] == "E1":
        flags.extend([raw_day == 0, finite_day == 0])
        labels.extend(["NO_DAY_QA50_AT_GRID", "DAY_QA50_NO_FINITE_CORRECTED_ANOMALY"])
    else:
        flags.extend([
            (raw_day == 0) & (raw_night == 0), raw_day == 0, raw_night == 0, raw_pair == 0,
            (finite_day == 0) & (finite_night == 0), finite_day == 0, finite_night == 0,
            (finite_day > 0) & (finite_night > 0),
        ])
        labels.extend([
            "NEITHER_DAY_NOR_NIGHT_QA50_AT_GRID", "NO_DAY_QA50_AT_GRID", "NO_NIGHT_QA50_AT_GRID",
            "DAY_AND_NIGHT_QA50_NEVER_COINCIDE", "NEITHER_FINITE_CORRECTED_ANOMALY",
            "NO_FINITE_DAY_CORRECTED_ANOMALY", "NO_FINITE_NIGHT_CORRECTED_ANOMALY",
            "FINITE_DAY_NIGHT_ANOMALIES_NEVER_COINCIDE",
        ])
    label = np.select(flags, labels, default="UNCLASSIFIED")
    assert not np.any(label == "UNCLASSIFIED")
    return product, label


def causes(ep, ev, members):
    frames, rows = [], []
    passed = {}
    for src in PLATFORMS:
        day, night = catalogue(src,"day"), catalogue(src,"night")
        passed["E1",src] = day
        passed["E3",src] = np.intersect1d(day, night)
    for (end, src, phase), q in ep.groupby(["endpoint","source","phase"]):
        q = q[[*ID, "endpoint", "source", "phase", "tSM", "supported",
               *[f"{prefix}_{c}" for prefix in ("pre", "post") for c in COUNTS]]].copy()
        for prefix, window in [("pre", PHASES[0]), ("post", phase)]:
            product, label = unavailable(q, prefix, window, passed[end, src])
            q[f"{prefix}_catalogue_dates"] = product
            q[f"{prefix}_reason"] = label
        q["primary_disposition"] = np.select(
            [q.supported, q.pre_n_date.eq(0) & q.post_n_date.eq(0), q.pre_n_date.eq(0)],
            ["SUPPORTED", "BOTH_WINDOWS_UNSUPPORTED", "PRE_UNSUPPORTED"], default="POST_UNSUPPORTED")
        frames.append(q)
    ep_status = pd.concat(frames, ignore_index=True).merge(
        members[["endpoint", *KEY, "M1_event", "M2_event_platform"]],
        on=["endpoint", *KEY], validate="many_to_one")
    parquet("A5_EVENT_PLATFORM_ATTRITION", ep_status)
    for (end, phase, src), q in ep_status.groupby(["endpoint","phase","source"]):
        for scope, eligible in [("FROZEN_ROSTER", q), ("FORMAL_STAGE_EP", q[q.supported]),
                                ("FORMAL_STAGE_EP_LOST_TO_M2", q[q.supported & ~q.M2_event_platform])]:
            for key in ["primary_disposition", "pre_reason", "post_reason"]:
                for reason, d in eligible.groupby(key):
                    rows.append(dict(table="EP_STAGE_REASON", endpoint=end, reference_stage=SHORT[phase],
                                     source=src, cohort=scope, variable=key, category=reason,
                                     n_event_platforms=len(d), n_events=d.event_id.nunique(), n_sites=d.site_id.nunique(),
                                     n_blocks=d[BLOCK].nunique(), denominator=len(eligible), fraction=len(d)/len(eligible)))
    for end, m in members.groupby("endpoint"):
        events = m.groupby(ID, as_index=False).agg(**{SHORT[p]: (SHORT[p], "any") for p in POST},
                                                  M1=("M1_event","any"), M2=("M2_event_platform","any"))
        e = events.copy()
        e["pattern"] = (
            e.POST1.astype(int).astype(str) + e.POST2.astype(int).astype(str) + e.POST3.astype(int).astype(str))
        for label, d in e.groupby("pattern"):
            rows.append(dict(table="EVENT_STAGE_SUPPORT_PATTERN", endpoint=end, cohort="FROZEN_ROSTER",
                             variable="stage_bits_POST1_POST2_POST3", category=label, n_events=len(d),
                             n_sites=d.site_id.nunique(), n_blocks=d[BLOCK].nunique(), denominator=len(e),
                             fraction=len(d)/len(e)))
        for phase in POST:
            s = SHORT[phase]
            present = m[m[s]].copy()
            lost = present[~present.M2_event_platform].copy()
            companions = [SHORT[p] for p in POST if p != phase]
            lost["pattern"] = np.select([~lost[companions[0]] & ~lost[companions[1]], ~lost[companions[0]]],
                                         ["MISSING_BOTH_OTHER_POST_WINDOWS", "MISSING_" + companions[0]],
                                         default="MISSING_" + companions[1])
            for (src, reason), d in lost.groupby(["source","pattern"]):
                denom = int(present.source.eq(src).sum())
                rows.append(dict(table="M0_TO_M2_EP_OTHER_STAGE_LOSS", endpoint=end, reference_stage=s,
                                 cohort="M0_LOST_EP", source=src, variable="missing_other_posts",
                                 category=reason, n_events=d.event_id.nunique(), n_sites=d.site_id.nunique(),
                                 n_blocks=d[BLOCK].nunique(), n_event_platforms=len(d),
                                 denominator=denom, fraction=len(d)/denom))
            other = ep_status[ep_status.endpoint.eq(end) & ep_status.phase.ne(phase) & ~ep_status.supported]
            by_reason = lost[[*KEY]].merge(other[[*KEY, "phase", "post_reason", BLOCK, "site_id"]],
                                           on=KEY, validate="one_to_many")
            for (src, absent, reason), d in by_reason.groupby(["source","phase","post_reason"]):
                denom = int(lost.source.eq(src).sum())
                rows.append(dict(table="M0_TO_M2_EP_MISSING_WINDOW_CAUSE_NONEXCLUSIVE", endpoint=end,
                                 reference_stage=s, affected_stage=SHORT[absent], cohort="M0_LOST_EP",
                                 source=src, variable="post_reason", category=reason, n_events=d.event_id.nunique(),
                                 n_sites=d.site_id.nunique(), n_blocks=d[BLOCK].nunique(),
                                 n_event_platforms=len(d), denominator=denom, fraction=len(d)/denom))
            gap = e[e[s] & e.M1 & ~e.M2]
            rows.append(dict(table="EVENT_PLATFORM_SWITCHING_AFTER_M1", endpoint=end, reference_stage=s,
                             cohort="M1_LOST_TO_M2", variable="platform_consistency", category="NO_SINGLE_PLATFORM_ALL_3",
                             n_events=len(gap), n_sites=gap.site_id.nunique(), n_blocks=gap[BLOCK].nunique(),
                             denominator=int(e.M1.sum()), fraction=len(gap)/e.M1.sum()))
    return rows


def characteristics(ev, layers):
    ev = ev.copy()
    month = ev.tSM_month
    ev["season_tSM"] = np.select([month.isin([12,1,2]), month.between(3,5), month.between(6,8)],
                                ["DJF", "MAM", "JJA"], default="SON")
    ev["period"] = np.where(ev.year <= 2020, "2001–2020", "2021–2024")
    attrs = ["year", "period", "tSM_month", "season_tSM", "lc_igbp_mode", "lag_group", BLOCK, "pilot_group"]
    quantitative = ["lag_days", "lat", "lon", "decline_pct_per_pentad", "low_percentile",
                    "duration_sustained_exit_pentads", "event_min_rzsm_SUST_spell_m3m3"]
    rows = []
    for end in ENDPOINTS:
        for phase in POST:
            sets = {s: set(layers[end,s,phase][1].event_id) for s in ("M0", "M1", "M2")}
            evs = {"M0": sets["M0"], "M1": sets["M1"], "M2": sets["M2"],
                   "M0_MINUS_M1": sets["M0"]-sets["M1"], "M1_MINUS_M2": sets["M1"]-sets["M2"],
                   "M0_MINUS_M2": sets["M0"]-sets["M2"]}
            for label, pool in evs.items():
                d = ev[ev.event_id.isin(pool)]
                meta = dict(endpoint=end, reference_stage=SHORT[phase], cohort=label, denominator=len(d))
                for k in attrs:
                    for name, a in d.groupby(k, dropna=False):
                        rows.append(dict(table="EVENT_CHARACTERISTICS", **meta, variable=k,
                                         category="MISSING" if pd.isna(name) else name,
                                         n_events=len(a), n_sites=a.site_id.nunique(),
                                         n_blocks=a[BLOCK].nunique(), fraction=len(a)/len(d)))
                for k in quantitative:
                    a = d[d[k].notna()]
                    rows.append(dict(table="EVENT_NUMERIC_CHARACTERISTICS", **meta, variable=k, n_events=len(a),
                                     n_sites=a.site_id.nunique(), n_blocks=a[BLOCK].nunique(),
                                     mean=a[k].mean(), median=a[k].median(), p25=a[k].quantile(.25),
                                     p75=a[k].quantile(.75), fraction=len(a)/len(d) if len(d) else np.nan))
    return rows


def spatial(ev, grid, layers, qc):
    cols = ["site_id", "lon", "lat", "west", "east", "south", "north", "pilot_group", "analysis_grid",
            "native_column", "native_row", BLOCK]
    f = grid[cols].copy()
    roster = ev.groupby("site_id").size()
    sealed = f.pilot_group.eq("BLIND12")
    f["frozen_events"] = f.site_id.map(roster).fillna(0).where(~sealed).astype("Int64")
    f["grid_disposition"] = np.select([sealed, ~f.analysis_grid, f.frozen_events.eq(0).fillna(False).to_numpy(dtype=bool)],
                                      ["BLIND12", "OUTSIDE_ANALYSIS", "NO_FROZEN_EVENT"], default="EVENT_CATALOGUE")
    check(qc, "BLIND12 grid indices retained and excluded", int(sealed.sum()), 12)
    for end in ENDPOINTS:
        for phase in POST:
            prefix = f"{end}_{SHORT[phase]}"
            for level in ("M0", "M1", "M2"):
                p, e = layers[end,level,phase]
                n = e.groupby("site_id").agg(events=("event_id","size"), event_platforms=("n_ep","sum"))
                ds = p.groupby("site_id").post_n_date.sum().rename("date_refs")
                for k in n:
                    f[f"{prefix}_{level}_{k}"] = f.site_id.map(n[k]).fillna(0).where(~sealed).astype("Int64")
                f[f"{prefix}_{level}_POST_date_refs"] = f.site_id.map(ds).fillna(0).where(~sealed).astype("Int64")
            a = f[f"{prefix}_M0_events"].astype(float)
            for level in ("M1","M2"):
                f[f"{prefix}_{level}_event_retention"] = f[f"{prefix}_{level}_events"].astype(float).div(a.where(a>0))
            f[f"{prefix}_support"] = np.select(
                [sealed, f[f"{prefix}_M2_events"].gt(0).fillna(False).to_numpy(dtype=bool),
                 a.gt(0)], ["BLIND12", "M2_SUPPORTED", "FORMAL_ONLY"], default="NO_FORMAL_SUPPORT")
    csv("A5_GRID_LEVEL_RETENTION", f)
    check(qc, "Spatial retention row count and sealed NA", len(f), _fd_config.expected("intersecting_cells"),
          len(f) == _fd_config.expected("intersecting_cells") and f.loc[sealed, f.columns.str.contains("_events$")].isna().all().all())
    return f


def attrition(ev, grid, ep, layers, membership, qc):
    reasons = causes(ep, ev, membership)
    rows = reasons + characteristics(ev, layers)
    csv("A5_SAMPLE_CHARACTERISTICS_AND_ATTRITION", rows)
    spatial(ev, grid, layers, qc)
