"""Reproduce and diagnose the frozen models. No model fitting occurs."""
import argparse

from baseline_a6 import *


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    args=parser.parse_args()
    sets, groups=gather_sets()
    fields=["event_id","site_id","event_year",BLOCK,"anchor","rapid_start","first_le20","t0_first_ge20",
            "t0_sustained_ge20","tSM_sustained_ge40","audit_A_max_source_date","audit_soil_latest_end",
            "audit_background_last_year","audit_tSM_confirmation_not_before",
            "audit_development_first20_availability","audit_landcover_predictor_year",
            *[f"target_{e}" for e in ENDPOINTS],*groups["P1"]]
    f=read(V411/"V411_EVENT_PHYSICAL_FEATURES.parquet",columns=list(dict.fromkeys(fields)))
    p=read(V411/"V411_TRACK_B_PROCESS_FEATURES.parquet")
    assert f.event_id.is_unique and not p.duplicated(["endpoint","event_id"]).any()
    base=gamm()
    print("GAMM full and term-level predictions reproduced",flush=True)
    a,splits=tracks(groups,f,p,base)
    replay_v412()
    csv("MODEL_BASELINE_REPRODUCTION",base)
    print("Frozen Track A/B and V412 pooled scores reproduced",flush=True)
    if not args.baseline_only:
        from timing_a6 import time_and_features
        from diagnostics_a6 import thermal_components, diagnose
        from leakage_a6 import audit_leakage
        from evidence_a6 import archived
        time_and_features(f, sets, groups)
        t=thermal_components(f)
        diagnose(a, splits, f, p, t, groups)
        print("Feature, transfer and endpoint-component diagnostics complete",flush=True)
        audit_leakage(f, splits, groups)
        archived(groups)
    csv("ACCEPTANCE_QC",QC)
    csv("INPUT_SHA256",list(INPUTS.values()))
    print(f"A6 numerical checks passed: {len(QC)}",flush=True)


if __name__=="__main__":
    main()
