"""Map the actual P1/T/R/Q columns to dates and GAMM inputs."""
import re

from core_a6 import *

GAMM_WATER_HEAT = ["pre_RootSM_32","pre_vpd_hourly_mean_kPa_32","pre_swdown_Wm2_32",
                   "pre_tmax_C_32","pre_precip_mm_32"]
GAMM_LC = ["lc_prior_forest_fraction","lc_prior_grass_fraction","lc_prior_crop_mosaic_fraction","lc_prior_shrub_fraction"]
GAMM_SPACE_SEASON = ["lon","lat","season_sin","season_cos"]
V410_FEATURE = "V410/code/features_v410.py"
V411_FEATURE = "V411/code/features_v411.py"


def definition(c, g):
    """Nominal support, calculation and any availability qualification."""
    phase = "strictly before the nominal tSM anchor"
    n = re.search(r"_(16|32|48)$",c)
    w = int(n.group(1)) if n else None
    window = f"[-{w},-1] days relative to tSM" if w else ""
    overlaps = f"potential calendar overlap {min(w,30)-5} days" if w else "event dependent"
    if g!="P1":
        desc = ("ERA5-Land mean on actual support dates by platform and stage, POST−PRE; E2 is "
                "EVENT change−C0 change on shared relative days and each arm's actual dates.")
        if c=="process_RootSM_change":
            desc = ("Frozen RZSM pentad mean inherited by actual support date, with the same stage contrasts as ERA; "
                    "some pentads finish after the nominal support day.")
        return ("[−30,−6] and [+4,+10] days from actual FD/C0 anchors",desc,"actual PRE dates",
                "retrospective. Depends on POST1 and realised LST QA/date support; no MODIS LST values",
                "V411/code/features_v411.py:74-89; V411/code/verify_support_v411.py:19-34")
    if c in ("lon","lat"):
        return "ERA grid centre","static coordinate","none","known for the grid cell",V410_FEATURE+":68-70"
    if c in ("event_year","season_sin","season_cos"):
        return ("event year and tSM calendar phase","season sine/cosine of year phase, or hydrological inventory year",
                "none","event-specific coding is conditional on known anchor",V410_FEATURE+":40")
    if c.startswith("lc_prior_"):
        return ("previous calendar year's land cover","MCD12Q1 native-grid summary or IGBP mode","none",
                "previous-year product; release latency not evaluated",V410_FEATURE+":48-57")
    if c.startswith("pre_"):
        desc = "daily ERA mean over finite days"
        if "precip" in c:
            desc="daily precipitation sum over finite days"
        if "RootSM" in c:
            desc="mean of RZSM completed pentads expanded over five no-leap days, clipped to the window"
        return window,desc,overlaps,phase,V410_FEATURE+":24-39"
    if c=="state_RootSM_last_completed":
        return "last pentad ending before tSM","RZSM of completed pentad","event dependent",phase,V410_FEATURE+":36-39"
    if c.startswith(("dev_before_onset_","dev_during_")):
        if c.startswith("dev_before_onset"):
            t="rapid_start−16 days through rapid_start−1 day"
        else:
            t="rapid_start through tSM−1 day"
        operation="ERA mean or precipitation sum; RootSM mean or minimum over completed pentad-days"
        return (t,operation,"event dependent","pre-anchor and based on frozen rapid_start",
                "V410/code/development_v410.py:18-35")
    if c.startswith("dev_"):
        common="derived from frozen percentile-based event boundaries and calendar distances"
        info = {
          "dev_rapid_to_first20_days":("rapid_start to first_le20","difference in calendar days; gated by first_le20 pentad availability"),
          "dev_rapid_to_cutoff_days":("rapid_start to tSM","difference in calendar days"),
          "dev_decline_pct_per_pentad":("rapid_start through first_le20","percentile-point drop divided by elapsed pentads; first_le20 completion required"),
          "dev_low_percentile":("first_le20 pentad","frozen RZSM percentile at first_le20; first_le20 completion required"),
          "dev_first_exit_to_cutoff_days":("t0_first_ge20 to tSM","calendar days; post-pentad availability gate"),
        }
        t,m=info[c]
        return t,m,"event dependent",common,V410_FEATURE+":41-46; V42 inventory:61-116"
    if c.startswith("phys_recent_minus_long_"):
        return "[-48,-1] days","16-day statistic minus 48-day statistic","potential calendar overlap 25 days",phase,V411_FEATURE+":94-95"
    if c in ("phys_RootSM_prior_percentile","phys_RootSM_season_anomaly"):
        op = ("100 × fraction of same-position prior-year values <= last completed pentad RZSM" if "percentile" in c
              else "last completed pentad RZSM minus mean of same-position prior-year values")
        return ("last completed pentad and same-position pentads in 2001–min(event year−1, 2020)",op,
                "event dependent",phase+"; at least 3 prior years",V411_FEATURE+":51-62")
    if c=="phys_recovery_observed_slope":
        return ("last and third-last completed pentads","difference in RootSM divided by difference in end dates",
                "event dependent",phase,V411_FEATURE+":55-60")
    if c in ("phys_rapid_deficit_integral","phys_development_min_prior_percentile"):
        if c=="phys_rapid_deficit_integral":
            tw="rapid_start through first_le20, completed before tSM"
            op="sum of positive (past-year same-position median − current RZSM) × five days"
        else:
            tw="rapid_start through last completed pentad before tSM"
            op="calculate each pentad's percentile against its own same-position prior years, then take the minimum"
        return tw,op,"event dependent",phase+"; baseline capped at 2020 and requires ≥3 years per pentad",V411_FEATURE+":63-70"
    if c.startswith("phys_RootSM_") and w:
        return (f"completed pentad end dates within {window}","RootSM slope, number of pentads, or end-date span",
                "event dependent",phase,V411_FEATURE+":61-62")
    if "_x_" in c or c=="phys_Bowen_32":
        t="32-day antecedent terms and prior-year cover where used"
        op="product of source columns"
        if c=="phys_Bowen_32":
            op="sensible / latent heat, using [-32,-1] means and absolute latent mean ≥10 W/m²"
        return t,op,"potential calendar overlap 25 days",phase,V411_FEATURE+":94-98"
    if w:
        op="slope, 90th percentile, or precipitation concentration (sum of squares divided by squared sum)"
        if "_season_anomaly_" in c or "_frequency_" in c:
            op=("smoothed (31 no-leap days) past-year calendar background, at least 3 years; anomalies or "
                "frequency above mean + SD, including joint hot and dry frequency")
        return window,op,overlaps,phase+"; past-year backgrounds where used capped at 2020",V411_FEATURE+":24-49"
    raise ValueError(c)


def time_and_features(f, sets, groups):
    refs={name:register(file) for name,file in {
        "V410_feature":V410/"code/features_v410.py", "V411_feature":V411/"code/features_v411.py",
        "development":V410/"code/development_v410.py", "support":V411/"code/verify_support_v411.py",
        "inventory":V42/"references/FD_P2_C_EVENT_INVENTORY.py"}.items()}
    timing, correspond = [], []
    exact = GAMM_WATER_HEAT + GAMM_LC + GAMM_SPACE_SEASON
    for g, names in groups.items():
        for c in names:
            window, calc, overlap, availability, lineage = definition(c,g)
            timing.append(dict(group=g,feature=c,physical_time_support=window,construction=calc,
                               PRE_overlap=overlap,POST1_information=g!="P1",endpoint_labels_as_values=False,
                               realised_MODIS_date_support=g!="P1",availability=availability,source=lineage))
            relation="P1_ONLY"
            if c in exact:
                relation="GAMM_EXACT_RAW_COLUMN"
            elif c=="event_year":
                relation="SAME_YEAR_VARIABLE_DIFFERENT_USE_GAMM_RANDOM_INTERCEPT"
            elif c.startswith("lc_prior_"):
                relation="P1_ONLY_ADDITIONAL_COVER"
            elif c.startswith(("pre_","phys_")) and any(x in c for x in ["RootSM","tmax_C","swdown_Wm2","precip","vpd"]):
                relation="RELATED_PHYSICAL_QUANTITY_DIFFERENT_WINDOW_OR_SUMMARY"
            elif g!="P1":
                relation="TRACK_B_CONTEMPORANEOUS_ONLY"
            correspond.append(dict(feature=c,group=g,comparison=relation,actual_window=window,
                                   shared_GAMM_observable=c in exact or c=="event_year"))
    for c in ["intercept","RootSM × four fractional land-cover terms","RootSM × VPD tensor",
              "RootSM × shortwave tensor", "year Gaussian random intercept", "200 km Gaussian random intercept"]:
        correspond.append(dict(feature=c,group="GAMM_TERM",comparison="GAMM_DESIGN_TERM",
                               shared_GAMM_observable=False))
    csv("FEATURE_TEMPORAL_PROVENANCE",timing)
    csv("FEATURE_CORRESPONDENCE",correspond)
    check("Temporal provenance covers all 157 ordered unique input columns",
          len(timing)==len({x["feature"] for x in timing})==157,len(timing),157)
    check("Track A audited feature list omits process, C0, target and support-audit inputs",
          not any(x.startswith(("process_","C0_","target_","audit_")) for x in groups["P1"]))
    for name,condition in {
        "P1 ante-date audit": f.audit_A_max_source_date.lt(f.anchor),
        "P1 completed soil pentad audit":f.audit_soil_latest_end.lt(f.anchor),
        "P1 prior-year background audit":f.audit_background_last_year.lt(f.event_year),
        "Frozen tSM anchor used by P1":pd.to_datetime(f.tSM_sustained_ge40).eq(f.anchor),
    }.items():
        check(name,condition.all(),int((~condition).sum()),0)
    calendar=read(A2/"A2_RZSM_FROZEN_PENTAD_CALENDAR.csv",parse_dates=["pentad_start","pentad_end_inclusive"])
    ends=calendar.set_index("pentad_start").pentad_end_inclusive
    # The next calendar day marks availability of each completed pentad under ideal input latency.
    for key,lag,k in [("anchor",1,"tSM_two_pentads"),("t0_sustained_ge20",2,"t0_three_pentads")]:
        idx=ends.index.get_indexer(pd.to_datetime(f[key]))
        assert (idx>=0).all() and (idx+lag < len(ends)).all()
        if key=="anchor":
            a=f[["event_id","event_year","anchor","audit_tSM_confirmation_not_before"]].copy()
        a[k]=ends.iloc[idx+lag].to_numpy()+np.timedelta64(1,"D")
    a["joint_catalogue_earliest"]=a[["tSM_two_pentads","t0_three_pentads"]].max(axis=1)
    a["joint_lag_days"]=(a.joint_catalogue_earliest-a.anchor).dt.days
    a["joint_confirmation_after_tSM_two_pentads"]=a.joint_catalogue_earliest.gt(a.tSM_two_pentads)
    a["joint_confirmation_after_POST1"]=a.joint_catalogue_earliest.gt(a.anchor+pd.Timedelta(days=10))
    check("Two qualifying tSM pentads end after POST1 starts",
          a.tSM_two_pentads.gt(a.anchor+pd.Timedelta(days=4)).all())
    parquet("ANCHOR_AVAILABILITY",a)
    csv("ANCHOR_AVAILABILITY_SUMMARY",a.groupby("joint_lag_days",as_index=False).agg(
        n_events=("event_id","size"),later_t0_gate=("joint_confirmation_after_tSM_two_pentads","sum"),
        after_POST1_last_day=("joint_confirmation_after_POST1","sum")))
    rows=[
        dict(comparison="GAMM vs LightGBM headline metrics",status="NOT_COMPARABLE",
             reason="GAMM includes known fitted random effects within sample; LightGBM uses held-out samples and broader predictors."),
        dict(comparison="LightGBM Reduced vs P1 same splits",status="NOT_REQUIRED",
             reason="Scope and input differences resolve the interpretation; archived feature-addition and capacity-matched controls establish incremental information. Exact GAMM-equivalent reduced comparison is unavailable and would answer a different architecture question."),
        dict(comparison="GAMM identical outer folds",status="NOT_EXECUTED",
             reason="No saved matched fold GAMMs. A rank comparison would require paired inputs, fold training and zero contributions for unseen levels."),
    ]
    old=read(V411/"V411_PAIRED_INCREMENTAL_BLOCK_CI.csv")
    old=old[old.contrast.isin(["feature_addition_fixed_selected_parameter_family","feature_addition_fixed_family","tuning_fixed_P1_features"])]
    rows.extend(old.assign(status="ARCHIVED_CONTROL",
                           reason="Matched events. P0/P1 feature addition has independently selected in-training iteration where specified by source.").to_dict("records"))
    csv("SAME_FEATURE_COMPARISON",rows)
