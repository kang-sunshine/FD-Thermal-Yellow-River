"""Estimate stage effects, support decomposition, actual anomalies and attenuation."""
from stats_a5 import *

COMPONENTS = ["pre_day", "post_day", "day_change_C", "pre_night", "post_night",
              "night_change_C", "pre_D", "post_D", "D_change_C"]
LEVELS = ["M0", "M1", "M2"]


def make_membership(ep, valid):
    m = ep[["endpoint", *ID, "source"]].drop_duplicates()
    for phase in POST:
        p = valid[valid.phase.eq(phase)][["endpoint", *KEY]].assign(**{SHORT[phase]: True})
        m = m.merge(p, on=["endpoint", *KEY], how="left", validate="one_to_one")
        m[SHORT[phase]] = m[SHORT[phase]].eq(True)
    m["M2_event_platform"] = m[[SHORT[p] for p in POST]].all(axis=1)
    events = m.groupby(["endpoint", "event_id"])[[SHORT[p] for p in POST]].transform("any")
    m["M1_event"] = events.all(axis=1)
    assert m.loc[m.M2_event_platform, "M1_event"].all()
    return m


def stage_levels(valid, membership, ids, w, boot):
    q = valid.merge(membership[["endpoint", *KEY, "M1_event", "M2_event_platform"]],
                    on=["endpoint", *KEY], validate="many_to_one")
    rows, support_rows, layers = [], [], {}
    for (end, phase), p in q.groupby(["endpoint", "phase"]):
        for level, data in [("M0", p), ("M1", p[p.M1_event]), ("M2", p[p.M2_event_platform])]:
            fields = ["value_C"] + (COMPONENTS if end == "E3" else COMPONENTS[:3])
            e = aggregate(data, fields)
            meta = dict(endpoint=end, phase=SHORT[phase], cohort=level, definition=INTERPRETATION[level])
            count = support(data, e, phase)
            b = draws(e, "value_C", ids, w)
            boot[f"{end}.{level}.{SHORT[phase]}.effect"] = b
            rows.append(dict(**meta, **count, estimate=e.value_C.mean(), **boot_fields(b)))
            support_rows.append(dict(**meta, **count))
            layers[end, level, phase] = (data, e)
    df = pd.DataFrame(support_rows)
    for unit in ("n_events", "n_sites", "n_event_platforms", "n_blocks"):
        denom = df[df.cohort.eq("M0")].set_index(["endpoint", "phase"])[unit]
        df[unit[2:] + "_retention_vs_M0"] = df[unit] / np.array([denom.loc[e,p] for e,p in zip(df.endpoint, df.phase)])
    for unit in ("n_events", "n_sites", "n_event_platforms", "n_blocks"):
        denom = df[df.cohort.eq("M1")].set_index(["endpoint", "phase"])[unit]
        df[unit[2:] + "_retention_vs_M1"] = df[unit] / np.array([denom.loc[e,p] for e,p in zip(df.endpoint, df.phase)])
    csv("A5_THREE_STAGE_COMMON_SUPPORT", df)
    csv("A5_M0_M1_M2_EFFECT_SUMMARY", rows)
    return layers


def counts_for_contrast(a, b, level):
    id_sets = set(a.event_id), set(b.event_id)
    return dict(n_events_earlier=len(a), n_events_later=len(b), n_events_overlap=len(set.intersection(*id_sets)),
                n_sites_earlier=a.site_id.nunique(), n_sites_later=b.site_id.nunique(),
                n_blocks_earlier=a[BLOCK].nunique(), n_blocks_later=b[BLOCK].nunique(),
                n_event_platforms_earlier=a.n_ep.sum(), n_event_platforms_later=b.n_ep.sum(),
                n_events=len(a) if level != "M0" else np.nan,
                n_sites=a.site_id.nunique() if level != "M0" else np.nan,
                n_blocks=a[BLOCK].nunique() if level != "M0" else np.nan,
                n_event_platforms=a.n_ep.sum() if level == "M2" else np.nan)


def paired_post_change(a, b, end, cname, qc):
    keys = [*ID, "source"]
    p = a.merge(b, on=keys, suffixes=("_early", "_late"), validate="one_to_one")
    assert len(a) == len(b) == len(p)
    result = p[keys].copy()
    result["effect"] = p.value_C_late - p.value_C_early
    check(qc, f"{end} {cname} M2 PRE physical date masks identical",
          int(p.pre_date_mask_early.ne(p.pre_date_mask_late).sum()), 0)
    fields = ["day"] if end == "E1" else ["day", "night", "D"]
    for field in fields:
        close(qc, f"{end} {cname} EP PRE {field}", p[f"pre_{field}_early"], p[f"pre_{field}_late"])
        result[field] = p[f"post_{field}_late"] - p[f"post_{field}_early"]
        close(qc, f"{end} {cname} EP PRE {field} cancellation", result[field],
              p[f"{field}_change_C_late"] - p[f"{field}_change_C_early"])
    close(qc, f"{end} {cname} EP endpoint cancellation", result.effect,
          result["day" if end == "E1" else "D"])
    if end == "E3":
        close(qc, f"{end} {cname} EP night minus day", result.effect, result.night - result.day)
    return aggregate(result, ["effect", *fields]), fields


def contrasts(layers, ids, w, boot, old, qc):
    rows, decom, components = [], [], []
    for end in ENDPOINTS:
        for name, (early, late) in CONTRASTS.items():
            point, dist = {}, {}
            for level in LEVELS:
                a, ae = layers[end, level, early]
                b, be = layers[end, level, late]
                point[level] = be.value_C.mean() - ae.value_C.mean()
                dist[level] = boot[f"{end}.{level}.{SHORT[late]}.effect"] - boot[f"{end}.{level}.{SHORT[early]}.effect"]
                extra = counts_for_contrast(ae, be, level)
                if level == "M1":
                    assert ae[ID].equals(be[ID])
                    extra["events_with_changed_platform_set"] = int(((ae.terra != be.terra) | (ae.aqua != be.aqua)).sum())
                if level == "M2":
                    h, fields = paired_post_change(a, b, end, name, qc)
                    assert ae[ID].equals(be[ID]) and ae[ID].equals(h[ID])
                    bd = draws(h, "effect", ids, w)
                    close(qc, f"{end} {name} independent paired estimate and all 1000 draws",
                          np.r_[h.effect.mean(), bd], np.r_[point[level], dist[level]])
                    point[level], dist[level] = h.effect.mean(), bd
                    field_draws = {}
                    for field in fields:
                        d = draws(h, field, ids, w)
                        field_draws[field] = d
                        boot[f"{end}.M2.{name}.{field}"] = d
                        components.append(dict(endpoint=end, phase=name, field=field,
                                               comparison="paired later minus earlier POST anomaly",
                                               estimate=h[field].mean(), **extra, **boot_fields(d)))
                    if end == "E3":
                        close(qc, f"{end} {name} paired component bootstrap closes", bd,
                              field_draws["night"] - field_draws["day"])
                boot[f"{end}.{level}.{name}.effect"] = dist[level]
                rows.append(dict(endpoint=end, contrast=name, cohort=level, definition=INTERPRETATION[level],
                                 earlier=SHORT[early], later=SHORT[late], estimate=point[level],
                                 **extra, **boot_fields(dist[level])))
            specs = {"event_composition": ("M0", "M1"), "platform_composition": ("M1", "M2"),
                     "total_support": ("M0", "M2")}
            changes = {}
            for label, (i, j) in specs.items():
                b = dist[j]-dist[i]
                val = point[j]-point[i]
                boot[f"{end}.{name}.{label}"] = b
                changes[label] = np.r_[val, b]
                decom.append(dict(endpoint=end, contrast=name, measure=label, estimate=val,
                                  n_M0_earlier=len(layers[end,"M0",early][1]),
                                  n_M0_later=len(layers[end,"M0",late][1]),
                                  n_M1=len(layers[end,"M1",early][1]), n_M2=len(layers[end,"M2",early][1]),
                                  **boot_fields(b)))
            close(qc, f"{end} {name} support decomposition point and all draws",
                  changes["total_support"], changes["event_composition"] + changes["platform_composition"])
    csv("A5_STAGE_CONTRAST_BOOTSTRAP", rows + old)
    csv("A5_SUPPORT_COMPOSITION_DECOMPOSITION", decom)
    return components


def anomalies(layers, ids, w, boot, components, qc):
    archive_path = ROOT / "JAG_SUPPLEMENTARY_FINAL/tables/Table_S3.csv"
    s3 = pd.read_csv(archive_path, low_memory=False)
    arc = s3[s3.panel.eq("A")]
    for end in ENDPOINTS:
        for phase in POST:
            _, original = layers[end, "M0", phase]
            for field in ["day"] if end == "E1" else ["day", "night"]:
                for prefix in ("pre", "post"):
                    v = f"{prefix}_{field}"
                    r = arc[arc.endpoint.eq(end) & arc.comparison_window.eq(phase) &
                            arc.variable.eq(f"{field}_{prefix.upper()}")].iloc[0]
                    d = draws(original,v,ids,w)
                    close(qc, f"Table S3A {end} {SHORT[phase]} {v}", [original[v].mean(), *np.quantile(d,[.025,.975])],
                          [r.estimate, r.ci_low, r.ci_high])
            p, e = layers[end, "M2", phase]
            fields = COMPONENTS[:3] if end == "E1" else COMPONENTS
            for field in fields:
                # PRE is common across phases; report it once.
                if field.startswith("pre_") and phase != POST[0]:
                    continue
                label = "PRE" if field.startswith("pre_") else SHORT[phase]
                b = draws(e, field, ids, w)
                boot[f"{end}.M2.{label}.{field}"] = b
                components.append(dict(endpoint=end, phase=label, field=field,
                                       comparison="POST minus PRE" if field.endswith("_change_C") else "actual anomaly",
                                       estimate=e[field].mean(), n_events=len(e), n_sites=e.site_id.nunique(),
                                       n_event_platforms=len(p), n_blocks=e[BLOCK].nunique(), **boot_fields(b)))
            close(qc, f"{end} {SHORT[phase]} M2 EP component identity", p.value_C,
                  p.day_change_C if end == "E1" else p.night_change_C-p.day_change_C)
    csv("A5_DAY_NIGHT_ANOMALY_COMPONENTS", components)
    cols = ["panel", "endpoint", "comparison_window", "phase", "overpass", "variable",
            "follow_up_rule", "analysis", "level", "scale_km", "interval", "n_events", "n_sites", "n_blocks",
            "estimate", "ci_low", "ci_high"]
    supplemental = s3[s3.endpoint.isin(ENDPOINTS)][cols].copy()
    supplemental["cohort_definition"] = supplemental.panel.map({
        "A": "Each phase uses its original sample; PRE may differ by phase cohort",
        "B": "Within a single POST stage, restrict dates strictly before next frozen rapid_start",
        "C": "Archived early-stage spatial designs; interval type preserved",
    })
    csv("A5_ARCHIVED_TABLE_S3_EVIDENCE", supplemental)


def attenuation(layers, ids, w, boot):
    rows = []
    tol = DESIGN["zero_C"]
    for end in ENDPOINTS:
        ea = [layers[end, "M2", phase][1] for phase in POST]
        assert ea[0][ID].equals(ea[1][ID]) and ea[0][ID].equals(ea[2][ID])
        f = ea[0].copy()
        v = {phase: e.value_C.to_numpy() for phase, e in zip(POST, ea)}
        sign = {p: np.select([x < -tol, x > tol], [-1, 1], default=0) for p, x in v.items()}
        meta = dict(endpoint=end, cohort="M2", n_events=len(f), n_sites=f.site_id.nunique(),
                    n_blocks=f[BLOCK].nunique(), n_event_platforms=f.n_ep.sum(), zero_tolerance_C=tol)

        def add(label, phase, estimate, dist, units, numerator=np.nan):
            boot[f"{end}.M2.{phase}.{label}"] = dist
            rows.append(dict(**meta, measure=label, phase_or_contrast=phase, estimate=estimate,
                             units=units, n_events_counted=numerator, **boot_fields(dist)))

        def event_metric(label, phase, vec, proportion=False):
            f["metric"] = vec
            add(label, phase, vec.mean(), draws(f, "metric", ids, w),
                "fraction of events" if proportion else "degC", vec.sum() if proportion else np.nan)

        names = {-1: "negative", 0: "zero", 1: "positive"}
        for phase in POST:
            for s, desc in names.items():
                event_metric("sign_" + desc, SHORT[phase], sign[phase] == s, True)
        direction = -1 if DESIGN["primary_direction"][end] == "negative" else 1
        event_metric("persistent_" + names[direction], "THREE_STAGES",
                     np.logical_and.reduce([sign[p] == direction for p in POST]), True)
        for name, (a,b) in CONTRASTS.items():
            d = np.abs(boot[f"{end}.M2.{SHORT[b]}.effect"]) - np.abs(boot[f"{end}.M2.{SHORT[a]}.effect"])
            val = abs(v[b].mean()) - abs(v[a].mean())
            add("abs_basin_mean_change", name, val, d, "degC")
            delta = np.abs(v[b]) - np.abs(v[a])
            event_metric("event_mean_abs_change", name, delta)
            event_metric("event_abs_decrease", name, delta < -tol, True)
            event_metric("event_abs_increase", name, delta > tol, True)
            event_metric("event_abs_unchanged", name, np.abs(delta) <= tol, True)
            if name != "D31":
                event_metric("any_sign_change_including_zero", name, sign[a] != sign[b], True)
                event_metric("strict_opposite_sign", name, sign[a]*sign[b] == -1, True)
                for i, li in names.items():
                    for j, lj in names.items():
                        event_metric(f"sign_transition_{li}_to_{lj}", name, (sign[a] == i) & (sign[b] == j), True)
    csv("A5_ABSOLUTE_ATTENUATION_SUMMARY", rows)


def analyze(ep, valid, ids, w, ix, old, qc):
    membership = make_membership(ep, valid)
    boot = {}
    layers = stage_levels(valid, membership, ids, w, boot)
    components = contrasts(layers, ids, w, boot, old, qc)
    anomalies(layers, ids, w, boot, components, qc)
    attenuation(layers, ids, w, boot)
    parquet("A5_COMMON_SUPPORT_MEMBERSHIP", membership)
    parquet("A5_BOOTSTRAP_DRAWS", pd.DataFrame(dict(replicate=np.arange(B), **boot)))
    np.savez_compressed(OUT / "A5_BLOCK_BOOTSTRAP_CONFIGURATION.npz",
                        block_ids=ids.to_numpy(dtype="U32"), indices=ix, weights=w, seed=SEED)
    return membership, layers
