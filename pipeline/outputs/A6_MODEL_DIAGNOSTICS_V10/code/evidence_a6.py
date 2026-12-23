"""Integrate S4/S6 using archived numbers, saved predictions, and actual tree counts."""
from core_a6 import *


def rows_equal(label, table, source, key, cols):
    a=table[key+cols]
    b=source[key+cols]
    assert not a.duplicated(key).any() and not b.duplicated(key).any()
    j=a.merge(b,on=key,validate="one_to_one",suffixes=("_table","_source"))
    check(label+" key coverage",len(j)==len(a),len(j),len(a))
    compare(label+" actual numerical fields",j[[c+"_table" for c in cols]],j[[c+"_source" for c in cols]])


def supplementary_s4(table):
    panel_a=table[table.panel.eq("A")]
    model=read(V410/"V410_GAMM_MODEL_SUMMARY.csv")
    ref=model[model.in_sample_R2.notna()].drop_duplicates("endpoint")
    rows_equal("S4A GAMM reported R² and sample",panel_a,ref,["endpoint"],
               ["n_events","n_sites","n_blocks","in_sample_R2"])
    curvature=read(V410/"V410_GAMM_NONLINEARITY_CONTRASTS.csv")
    corner=read(V410/"V410_GAMM_IQR_INTERACTION_CONTRASTS.csv")
    rows_equal("S4B exploratory curvature",table[table.panel.eq("B")],curvature,
               ["endpoint","variable"],["low_x","middle_x","high_x","curvature_contrast_C","CI_low","CI_high"])
    rows_equal("S4C IQR interaction and four-corner support",table[table.panel.eq("C")],corner,
               ["endpoint","variable1","variable2"],
               ["x25","x75","y25","y75","interaction_difference_C","minimum_corner_local_support","CI_low","CI_high"])
    supported=corner.minimum_corner_local_support.ge(20)
    check("S4C corner minimum withholds unsupported contrasts and intervals",
          supported.eq(corner.supported_corners).all() and
          supported.eq(corner[["interaction_difference_C","CI_low","CI_high"]].notna().all(axis=1)).all(),
          int(supported.sum()), "exactly the rows with all four corners meeting the frozen minimum")


def supplementary_s6(s, groups):
    sets=js(V412/"V412_MODEL_FEATURES.json")
    expected={k:groups["P1"]+sum([groups[g] for g in v],[]) for k,v in
              {"B0":[],"B1":["T"],"B2":["R"],"B3":["T","R"],"B4":["T","R","Q"]}.items()}
    check("V412 B0–B4 exact feature memberships",all(len(sets[k])==len(v) and set(sets[k])==set(v)
                                                       for k,v in expected.items()))
    check("V412 B0–B3 constructed in declared order",all(sets[k]==expected[k] for k in ("B0","B1","B2","B3")))
    cap=read(V412/"V412_ACTUAL_TREE_AND_PREPROCESSING_AUDIT.csv")
    cap=cap[cap.model.isin(expected)]
    manifest=js(V412/"V412_FROZEN_CAPACITY_AND_SPLITS.json")
    m0=pd.DataFrame(manifest).rename(columns={"iteration":"frozen_A_iteration"})
    cap["parent"]=cap.target.replace({"DAY_COMPONENT":"E3","NIGHT_COMPONENT":"E3"})
    cap=cap.merge(m0[["parent","job","frozen_A_iteration"]],on=["parent","job"],validate="many_to_one")
    assert cap.actual_trees.eq(cap.requested_trees).all() and cap.actual_trees.eq(cap.frozen_A_iteration).all()
    check("B0–B4 saved models share A tree capacity within target/job and replay",
          cap.n_features.eq(cap.model.map({k:len(v) for k,v in expected.items()})).all() and
          cap.reload_error.fillna(0).abs().max()<=EPS,len(cap))
    legacy=read(V412/"V412_B4_LEGACY_REPLICATION_AUDIT.csv")
    check("Legacy B vs fixed-A-capacity B4 actual outer cases",len(legacy)==18 and
          legacy.input_columns_identical.all() and not legacy.same_tree_count.any() and
          legacy.maximum_imputation_difference.eq(0).all() and legacy.legacy_prediction_replay_error.eq(0).all(),
          len(legacy),18)
    for r in legacy.itertuples():
        model=js(V411/f"models/{r.target}/{r.job}/B_P1_LGB/evaluation.json")
        check(f"{r.target} {r.job} B4 preserves model input order",model["features"]==sets["B4"])
    csv("CAPACITY_AND_REPLAY_EVIDENCE",legacy)
    current=read(OUT/"A6_MODEL_BASELINE_REPRODUCTION.csv")
    rows_equal("S6A Track A/B",s[s.panel.eq("A")],current,["endpoint","scope","model"],["n_events","R2","RMSE","MAE"])
    perf=read(V412/"V412_ALL_MODEL_PERFORMANCE.csv").rename(columns={"validation":"scope"})
    rows_equal("S6B B0–B4",s[s.panel.eq("B")],perf.rename(columns={"target":"endpoint"}),
               ["endpoint","scope","model"],["n_events","R2","RMSE","MAE"])
    ci=read(V412/"V412_SPATIAL_BLOCK_BOOTSTRAP.csv")
    sub=s[s.panel.eq("C")]
    cols=["n_events","delta_R2","delta_MSE_C2","delta_R2_CI_low","delta_R2_CI_high","delta_MSE_C2_CI_low","delta_MSE_C2_CI_high"]
    rows_equal("S6C R|T and T|R",sub,ci,["target","scope","contrast"],cols)
    for r in sub.itertuples():
        q=read(V412/f"bootstrap/{r.target}_{r.scope}_{r.contrast}.parquet")
        ends=q[["delta_R2","delta_MSE_C2"]].quantile([.025,.975]).to_numpy().T.ravel()
        compare(f"V412 inference draws {r.target} {r.scope} {r.contrast}",ends,
                [r.delta_R2_CI_low,r.delta_R2_CI_high,r.delta_MSE_C2_CI_low,r.delta_MSE_C2_CI_high])
    dn=read(V412/"V412_DAY_NIGHT_INFORMATION_CONTRAST.csv")
    dnc=["n_events","DAY_delta_R2","NIGHT_delta_R2","DAY_delta_MSE_C2","NIGHT_delta_MSE_C2",
         "DAY_target_variance","NIGHT_target_variance","night_minus_day_delta_R2_CI_low","night_minus_day_delta_R2_CI_high",
         "night_minus_day_delta_MSE_C2_CI_low","night_minus_day_delta_MSE_C2_CI_high"]
    rows_equal("S6C same E3 events DAY/NIGHT",s[s.panel.eq("C_components")],dn,["scope","contrast"],dnc)
    models=read(V412/"V412_DAY_NIGHT_COMPONENT_MODELS.csv").rename(columns={"validation":"scope"})
    rows_equal("S6D direct/indirect E3 scores",s[s.panel.eq("D")],models,["scope","target","model"],["n_events","R2","RMSE","MAE"])
    direct=read(V412/"V412_DIRECT_VS_INDIRECT_E3.csv")
    rows_equal("S6D paired direct/indirect E3 contrasts",s[s.panel.eq("D_contrasts")],direct,["scope","model"],
               ["n_events","indirect_R2","direct_R2","delta_R2","delta_R2_CI_low","delta_R2_CI_high"])
    parts=read(V412/"V412_ALL_EVENT_PREDICTIONS.parquet",filters=[("target","in",["DAY_COMPONENT","NIGHT_COMPONENT"]),
                                                               ("validation","in",list(SCOPES))])
    ind=read(V412/"V412_INDIRECT_E3_EVENT_PREDICTIONS.parquet",filters=[("validation","in",list(SCOPES))])
    id=["event_id","validation","job","model"]
    mix=parts.pivot(index=id,columns="target",values="predicted").reset_index().merge(ind,on=id,validate="one_to_one")
    compare("Indirect E3 prediction is paired NIGHT minus DAY",mix.NIGHT_COMPONENT-mix.DAY_COMPONENT,mix.predicted)
    for key,q in mix.groupby(["validation","model"]):
        r=direct[direct.scope.eq(key[0])&direct.model.eq(key[1])].iloc[0]
        compare("E3 indirect pooled "+"/".join(key),[metrics(q.observed,q.predicted)["R2"],len(q)],
                [r.indirect_R2,r.n_events])
    aux=SUPP.parent/"new_results"
    sw=read(aux/"Downward_ablation_results.csv")
    rows_equal("S6E full R and SW-only",s[s.panel.eq("E")],sw,["scope","model"],["n_events","R2","RMSE","MAE","delta_R2",
                                                                             "delta_R2_CI_low","delta_R2_CI_high"])
    sp=read(aux/"Downward_heldout_predictions.parquet")
    for k,q in sp.groupby(["validation","model"]):
        r=sw[sw.scope.eq(k[0])&sw.model.eq(k[1])].iloc[0]
        vals=metrics(q.observed,q.predicted)
        compare("SW archive pooled "+"/".join(k),[vals[x] for x in ("R2","RMSE","MAE","n_events")],
                r[["R2","RMSE","MAE","n_events"]])
    register(SUPP.parent/"code/downward_ablation.py")
    js(aux/"Downward_configuration.json")
    configs=js(aux/"Actual_model_configurations.json")
    config_rows=pd.json_normalize(configs)
    csv("S6_ARCHIVED_ACTUAL_CONFIGURATIONS",config_rows)
    return legacy


def archived(groups):
    s4=read(SUPP/"Table_S4.csv")
    s6=read(SUPP/"Table_S6.csv")
    supplementary_s4(s4)
    supplementary_s6(s6,groups)
    s4["source_file"]="JAG_SUPPLEMENTARY_FINAL/tables/Table_S4.csv"
    s6["source_file"]="JAG_SUPPLEMENTARY_FINAL/tables/Table_S6.csv"
    s4["table"]="S4"
    s6["table"]="S6"
    csv("ARCHIVED_S4_S6_EVIDENCE",pd.concat([s4,s6],ignore_index=True))
