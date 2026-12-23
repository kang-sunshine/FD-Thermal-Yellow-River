"""Reproduce historical intervals and estimate A5 contrasts with shared block draws."""
from core_a5 import *

CONTRASTS = {"D21": (POST[0], POST[1]), "D31": (POST[0], POST[2]), "D32": (POST[1], POST[2])}
INTERPRETATION = {"M0": "phase-specific cohorts", "M1": "common events, phase-specific platforms",
                  "M2": "common event-platforms, fixed PRE"}


def weights(indices, n):
    return np.stack([np.bincount(draw, minlength=n) for draw in indices]).astype("int32")


def aggregate(q, fields):
    return q.assign(terra=q.source.eq("TERRA"), aqua=q.source.eq("AQUA")).groupby(ID, as_index=False).agg(
        **{c: (c, "mean") for c in fields},
        n_ep=("source", "size"), terra=("terra", "any"), aqua=("aqua", "any"),
    )


def draws(e, field, ids, w, key=BLOCK):
    d = e.groupby(key)[field].agg(["sum", "count"]).reindex(ids, fill_value=0)
    n = w @ d["count"].to_numpy()
    return np.divide(w @ d["sum"].to_numpy(), n, out=np.full(len(w), np.nan), where=n > 0)


def boot_fields(dist):
    fin = dist[np.isfinite(dist)]
    low, high = np.quantile(fin, [.025, .975]) if len(fin) else (np.nan, np.nan)
    return dict(ci_low=low, ci_high=high, interval="POINTWISE_PERCENTILE_95_200KM",
                bootstrap_draws=B, finite_draws=len(fin), seed=SEED)


def block_support(qc, valid):
    p = V49 / "V49_BLOCK200_E1_E3_COMMON_DRAWS.npz"
    with np.load(p) as a:
        ids, ix = pd.Index(a["block_ids"]), a["indices"]
    check(qc, "Frozen spatial block union and sequence", len(ids), 42,
          len(ids) == 42 and set(ids) == set(valid[BLOCK]) and
          np.array_equal(ix, np.random.default_rng(SEED).integers(0, len(ids), size=(B, len(ids)))))
    return ids, weights(ix, len(ids)), ix


def support(q, e, phase):
    s = dict(n_events=len(e), n_sites=e.site_id.nunique(), n_blocks=e[BLOCK].nunique(),
             n_event_platforms=len(q), Terra_only=int((e.terra & ~e.aqua).sum()),
             Aqua_only=int((e.aqua & ~e.terra).sum()), both_platforms=int((e.terra & e.aqua).sum()),
             Terra_event_platforms=int(e.terra.sum()), Aqua_event_platforms=int(e.aqua.sum()))
    for prefix, window in [("pre", PHASES[0]), ("post", phase)]:
        lo, hi = WINDOWS[window]
        a = q[f"{prefix}_n_date"]
        s[f"{prefix}_date_refs"] = a.sum()
        s[f"{prefix}_calendar_days"] = hi - lo + 1
        s[f"{prefix}_calendar_coverage_fraction"] = a.mean() / (hi-lo+1)
        for key, fn in [("min", 0), ("p05", .05), ("p25", .25), ("median", .5),
                        ("p75", .75), ("p95", .95), ("max", 1)]:
            s[f"{prefix}_dates_per_EP_{key}"] = a.quantile(fn)
        s[f"{prefix}_dates_per_EP_mean"] = a.mean()
    return s


def baseline(valid, ids, w, qc):
    vci = pd.read_csv(V48 / "V48_BOOTSTRAP_CI.csv")
    vmain = pd.read_csv(V48 / "V48_MAIN_EFFECT_ESTIMATES.csv")
    bci = pd.read_csv(V49 / "V49_E1_E3_E2_SPATIAL_BLOCK_CI.csv")
    bci = bci[bci.analysis.eq("V48_EARLY_FIXED") & bci.scale_km.eq(200)]
    archive = np.load(V48 / "V48_PRIMARY_COMMON_BOOTSTRAP_DRAWS.npz")
    barch = np.load(V49 / "V49_BLOCK200_E1_E3_COMMON_DRAWS.npz")
    main = pd.read_parquet(V48 / "V48_MAIN_EVENT_EQUAL_EFFECTS.parquet",
                           columns=["event_id", "site_id", "endpoint", "phase", "value", "n_sensors"])
    assert len(main) == main.event_id.groupby([main.endpoint, main.phase, main.event_id]).ngroups
    native_early, block_early, skeleton = {}, {}, {}
    rows = []
    for (endpoint, phase), q in valid.groupby(["endpoint", "phase"], sort=True):
        e = aggregate(q, ["value_C"])
        point = e.value_C.mean()
        old_e = main[main.endpoint.eq(endpoint) & main.phase.eq(phase)].set_index("event_id").loc[e.event_id]
        assert len(old_e) == len(e) and np.array_equal(old_e.site_id, e.site_id)
        assert np.array_equal(old_e.n_sensors, e.n_ep)
        close(qc, f"{endpoint} {SHORT[phase]} event endpoints", e.value_C, old_e.value)
        expected = vmain[vmain.endpoint.eq(endpoint) & vmain.phase.eq(phase)].iloc[0]
        totals = support(q, e, phase)
        check(qc, f"{endpoint} {SHORT[phase]} official event and site support", f"{len(e)}/{totals['n_sites']}",
              f"{expected.n_events}/{expected.n_sites}")
        close(qc, f"{endpoint} {SHORT[phase]} official effect", [point], [expected.estimate])
        if phase == POST[0]:
            sites = pd.Index(archive["site_id"])
            ix = archive["site_indices"]
            assert np.array_equal(ix, np.random.default_rng(SEED).integers(0, len(sites), size=(B, len(sites))))
        else:
            sites = pd.Index(sorted(e.site_id.unique()))
            ix = np.random.default_rng(SEED).integers(0, len(sites), size=(B, len(sites)))
        native = draws(e, "value_C", sites, weights(ix, len(sites)), key="site_id")
        dist = draws(e, "value_C", ids, w)
        if phase == POST[0]:
            native_early[endpoint] = native
            block_early[endpoint] = dist
        skeleton[endpoint, phase] = dict(endpoint=endpoint, phase=SHORT[phase], frozen_phase=phase,
                                        estimate_C=point, **totals)
        for design, samples, source in [("V48 native grid", native, vci), ("V49 200 km", dist, bci)]:
            if design == "V49 200 km" and phase != POST[0]:
                continue
            r = source[source.endpoint.eq(endpoint) & source.interval.str.startswith("NOMINAL")]
            if design == "V48 native grid":
                r = r[r.phase.eq(phase)]
            assert len(r) == 1
            r = r.iloc[0]
            ends = np.quantile(samples, [.025,.975])
            close(qc, f"{endpoint} {SHORT[phase]} {design} interval", ends, [r.ci_low, r.ci_high])
            rows.append(dict(**skeleton[endpoint, phase], resampling=design, interval=r.interval,
                             ci_low=ends[0], ci_high=ends[1], archived_estimate_C=r.estimate,
                             archived_CI_low=r.ci_low, archived_CI_high=r.ci_high))
    for design, d, source, arc, key in [
        ("V48 native grid", native_early, vci, archive, "E1_E3_estimates"),
        ("V49 200 km", block_early, bci, barch, "estimates"),
    ]:
        dist = np.column_stack([d[e] for e in ENDPOINTS])
        close(qc, design + " 1000 archived early effect draws", dist, arc[key])
        points = np.array([skeleton[e, POST[0]]["estimate_C"] for e in ENDPOINTS])
        se = dist.std(axis=0, ddof=1)
        critical = np.quantile(np.max(np.abs((dist-points)/se), axis=1), .95)
        for j, e in enumerate(ENDPOINTS):
            r = source[source.endpoint.eq(e) & source.interval.str.startswith("SIMULTANEOUS")].iloc[0]
            low, high = points[j] - critical * se[j], points[j] + critical * se[j]
            close(qc, f"{design} {e} archived early simultaneous interval", [low, high, critical],
                  [r.ci_low, r.ci_high, r.critical_maxT])
            rows.append(dict(**skeleton[e, POST[0]], resampling=design, interval=r.interval, ci_low=low,
                             ci_high=high, archived_estimate_C=r.estimate, archived_CI_low=r.ci_low,
                             archived_CI_high=r.ci_high))
    csv("A5_BASELINE_REPRODUCTION", rows)


def old_pairwise(valid, qc):
    source = pd.read_csv(V48 / "V48_WITHIN_EVENT_EARLY_LATE_STAGE_DIFFERENCES.csv")
    output = []
    for endpoint in ENDPOINTS:
        main = valid[valid.endpoint.eq(endpoint)]
        early = main[main.phase.eq(POST[0])]
        for cname in ("D21", "D31"):
            _, phase = CONTRASTS[cname]
            later = main[main.phase.eq(phase)][KEY+["value_C"]]
            paired = early.merge(later, on=KEY, suffixes=("_early", "_late"), validate="one_to_one")
            paired["difference"] = paired.value_C_late - paired.value_C_early
            e = aggregate(paired, ["difference"])
            sites = pd.Index(sorted(e.site_id.unique()))
            ix = np.random.default_rng(SEED).integers(0, len(sites), size=(B, len(sites)))
            dist = draws(e, "difference", sites, weights(ix, len(sites)), key="site_id")
            ends = np.quantile(dist, [.025, .975])
            r = source[source.endpoint.eq(endpoint) & source.comparison.eq(phase + "_MINUS_POST4_10")].iloc[0]
            close(qc, f"{endpoint} {cname} archived two-window comparison", [e.difference.mean(), *ends],
                  [r.estimate, r.ci_low, r.ci_high])
            check(qc, f"{endpoint} {cname} archived two-window sample", f"{len(e)}/{len(sites)}",
                  f"{r.n_events}/{r.n_sites}")
            output.append(dict(endpoint=endpoint, contrast=cname, cohort="V48 two-window common event-platforms",
                               estimate=e.difference.mean(), ci_low=ends[0], ci_high=ends[1],
                               n_events=len(e), n_sites=len(sites), n_event_platforms=len(paired),
                               n_blocks=e[BLOCK].nunique(), interval="V48_POINTWISE_95_NATIVE_GRID",
                               bootstrap_draws=B, finite_draws=B, seed=SEED))
    return output
