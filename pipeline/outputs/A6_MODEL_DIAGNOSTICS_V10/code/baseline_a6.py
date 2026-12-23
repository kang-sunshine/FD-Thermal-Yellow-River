"""Replay saved GAMMs and frozen outer predictions without fitting."""
import warnings

import joblib

from core_a6 import *


def gamm():
    source = V410/"code/gamm_v410.py"
    register(source)
    register(V410/"code/common_v410.py")
    sys.path.insert(0, str(source.parent))
    from gamm_v410 import Design, VARS, LC

    cols = ["event_id","site_id","event_year",BLOCK,"season_sin","season_cos","lon","lat",*VARS,*LC,
            *[f"target_{e}" for e in ENDPOINTS]]
    archive = read(V410/"V410_GAMM_MODEL_SUMMARY.csv")
    d = read(V410/"V410_EVENT_DRIVER_DATASET.parquet", columns=cols)
    stats, baselines, components = [], [], []
    for end in ENDPOINTS:
        f = V410/f"gamm/{end}_fitted_gamm.joblib"
        model = joblib.load(register(f))
        obj = Design.__new__(Design)
        obj.__dict__.update(model["design_state"])
        old = read(V410/f"gamm/{end}_fit_predictions.parquet")
        q = d[d[f"target_{end}"].notna()].set_index("event_id").loc[old.event_id].reset_index()
        assert old.event_id.is_unique and len(q)==d[f"target_{end}"].notna().sum()
        assert q[["site_id","event_year",BLOCK]].equals(old[["site_id","event_year",BLOCK]])
        X = obj.matrix(q)
        b = model["beta"]
        y = q[f"target_{end}"].to_numpy()
        fresh = X@b
        compare(f"{end} GAMM full predictions", fresh, old.fitted)
        compare(f"{end} GAMM frozen residuals", y-fresh, old.residual)
        pieces = {name:X[:,idx]@b[idx] for name,idx in obj.groups.items()}
        par = X[:,:obj.nfixed]@b[:obj.nfixed]
        sm = sum(v for name,v in pieces.items() if name.startswith("smooth_"))
        tensor = sum(v for name,v in pieces.items() if name.startswith("tensor_"))
        year = pieces["random_event_year"]
        geo = pieces["random_block_200km"]
        g1 = par + sm + tensor
        compare(f"{end} GAMM fitted terms sum", fresh, g1+year+geo)
        unknown = q.iloc[:4].assign(event_year=-999,block_200km="NO_RANDOM_LEVEL")
        compare(f"{end} GAMM omitted-year/block counterfactual", obj.matrix(unknown)@b, g1[:4])
        refs = {"G0":np.full(len(y),b[0]), "G0_TRAIN_MEAN":np.full(len(y),y.mean()), "PARAMETRIC":par,
                "G1":g1, "G1_PLUS_YEAR":g1+year, "G1_PLUS_BLOCK":g1+geo, "G2":fresh}
        g1m = metrics(y,g1)
        meta = dict(endpoint=end,scope="in_sample",n_sites=q.site_id.nunique(),n_blocks=q[BLOCK].nunique(),
                    n_years=q.event_year.nunique(),link="Gaussian identity")
        for label, pred in refs.items():
            row=metrics(y,pred)
            stats.append(dict(**meta,model=label,**row,delta_MSE_vs_G1=row["MSE"]-g1m["MSE"],
                              delta_RMSE_vs_G1=row["RMSE"]-g1m["RMSE"],delta_R2_vs_G1=row["R2"]-g1m["R2"]))
        for name, pred in {"parametric_including_intercept":par, "univariate_smooths":sm, "tensor_interactions":tensor,
                           "year_intercept":year, "block_intercept":geo, **pieces}.items():
            stats.append(dict(**meta, model="TERM_CONTRIBUTION", term=name, n_events=len(y),
                              predicted_mean=pred.mean(),predicted_variance=pred.var(),
                              covariance_with_observed=np.mean((pred-pred.mean())*(y-y.mean()))))
        record = archive[archive.endpoint.eq(end) & archive.in_sample_R2.notna()].iloc[0]
        gm = metrics(y,fresh)
        compare(f"{end} frozen GAMM summary", [len(q),q.site_id.nunique(),gm["R2"]],
                [record.n_events,record.n_sites,record.in_sample_R2])
        baselines.append(dict(**meta, model="G2", **gm, frozen_R2=record.in_sample_R2, source="V410 fitted GAMM"))
        components.append(old[["event_id","site_id","event_year",BLOCK]].assign(
            endpoint=end,observed=y, G0=b[0],parametric=par,smooth=sm,tensor=tensor,G1=g1,
            year_intercept=year,block_intercept=geo,G2=fresh,residual=y-fresh))
    csv("GAMM_FIT_AND_RANDOM_EFFECT_DIAGNOSTICS", stats)
    parquet("GAMM_EVENT_CONTRIBUTIONS",pd.concat(components,ignore_index=True))
    return baselines


def model_dir(end,scope,fold,model):
    return V411/f"models/{end}/{scope}_{fold}/{model}"


def split(end,scope,fold,model=MODELS["A"]):
    return read(model_dir(end,scope,fold,model)/"split_ids.parquet")


def load_booster():
    try:
        import lightgbm
    except (ImportError, OSError):
        return None
    return lightgbm.Booster


def tracks(groups, f, proc, previous):
    a = read(V411/"V411_ALL_EVENT_PREDICTIONS.parquet",
             filters=[("model","in",list(MODELS.values())),("validation","in",list(SCOPES))])
    assert not a.duplicated(["endpoint","validation","model","event_id"]).any()
    compare("Track A/B archived residual field", a.observed-a.predicted, a.residual)
    fp = f.set_index("event_id")
    p = proc.set_index(["endpoint","event_id"])
    bmodel = load_booster()
    fold_rows, model_config = [], []
    split_info = {}
    for (end,scope,fold,model), q in a.groupby(["endpoint","validation","fold","model"]):
        b = model_dir(end,scope,fold,model)
        part = split(end,scope,fold,model)
        te = part[part.role.eq("test")]
        tr = part[part.role.eq("train")]
        meta = js(b/"evaluation.json")
        pr = joblib.load(register(b/"preprocessor.joblib"))
        expected_cols = groups["P1"] if model == MODELS["A"] else sum(groups.values(), [])
        label=f"{end} {scope}_{fold} {model}"
        check(label+" frozen configured features", set(pr["features"])==set(expected_cols) and
              pr["features"]==meta["features"] and len(pr["features"])==len(expected_cols),
              len(pr["features"]),len(expected_cols))
        assert not part.event_id.duplicated().any() and set(te.event_id)==set(q.event_id)
        if model == MODELS["A"]:
            split_info[end,scope,fold] = part
        else:
            pd.testing.assert_frame_equal(part.sort_values("event_id").reset_index(drop=True),
                                          split_info[end,scope,fold].sort_values("event_id").reset_index(drop=True))
        compare(label+" ordered event labels", q.observed, fp.loc[q.event_id,"target_"+end])
        pred = read(b/"predictions.parquet", columns=["event_id","observed","predicted"]).set_index("event_id")
        compare(label+" per-model saved predictions", q[["observed","predicted"]], pred.loc[q.event_id])
        train = fp.loc[tr.event_id, groups["P1"]].copy()
        test = fp.loc[q.event_id, groups["P1"]].copy()
        if model == MODELS["B"]:
            train = train.join(p.loc[end],how="left",validate="one_to_one")
            test = test.join(p.loc[end],how="left",validate="one_to_one")
        values = train[pr["features"]].to_numpy(float)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="All-NaN slice encountered")
            med=np.nanmedian(values, axis=0)
        med=np.where(np.isfinite(med), med, 0.)
        j=pr["features"].index("lc_prior_igbp_mode")
        mode=train["lc_prior_igbp_mode"].mode()
        med[j]=float(mode.iloc[0]) if len(mode) else 0.
        assert pr["cat"]==[j]
        compare(label+" imputation using train rows only", med, pr["median"])
        booster_file = register(b/"model.txt")
        replay_status = "SAVED_PREDICTIONS_VALIDATED"
        if bmodel is not None:
            trees=bmodel(model_str=booster_file.read_text(encoding="utf-8"))
            x=test[pr["features"]].to_numpy(float)
            live=trees.predict(np.where(np.isfinite(x),x,pr["median"]),num_threads=3)
            compare(label+" saved model replay", live,q.predicted)
            assert trees.num_trees()==meta["iteration"]
            replay_status="SAVED_MODEL_REPLAYED"
        m=metrics(q.observed,q.predicted)
        compare(label+" evaluation JSON metrics",[m[k] for k in ("n_events","R2","RMSE","MAE")],
                [meta["test"][k] for k in ("n_test","R2","RMSE","MAE")])
        assert len(tr)==meta["n_train"]
        fold_rows.append(dict(endpoint=end,scope=scope,fold=fold,model=model,n_train=len(tr),
                              train_year_min=tr.event_year.min(),train_year_max=tr.event_year.max(),
                              test_year_min=te.event_year.min(),test_year_max=te.event_year.max(),**m))
        model_config.append(dict(endpoint=end,scope=scope,fold=fold,model=model,
                                 n_features=len(pr["features"]),iteration=meta["iteration"],
                                 model_replay=replay_status,parameters=json.dumps(meta["parameters"],sort_keys=True)))
    frozen = pd.concat([read(V411/f"V411_TRACK_{t}_MODEL_COMPARISON.csv") for t in MODELS])
    for (end,scope,model), q in a.groupby(["endpoint","validation","model"]):
        record=frozen[frozen.endpoint.eq(end)&frozen.validation.eq(scope)&frozen.model.eq(model)].iloc[0]
        vals=metrics(q.observed,q.predicted)
        compare(f"{end} {scope} {model} pooled official metrics",
                [vals[k] for k in ("n_events","R2","RMSE","MAE")],record[["n_test","R2","RMSE","MAE"]])
        oldfold=[x for x in fold_rows if (x["endpoint"],x["scope"],x["model"])==(end,scope,model)]
        previous.append(dict(endpoint=end,scope=scope,model=model,n_sites=q.site_id.nunique(),n_blocks=q[BLOCK].nunique(),
                             n_years=q.event_year.nunique(),**vals,frozen_R2=record.R2,
                             arithmetic_mean_fold_R2=np.mean([s["R2"] for s in oldfold]),
                             source="V411 pooled held-out predictions"))
    csv("OUTER_FOLD_METRICS",fold_rows)
    csv("ACTUAL_MODEL_CONFIGURATIONS",model_config)
    return a, split_info


def replay_v412():
    q=read(V412/"V412_ALL_EVENT_PREDICTIONS.parquet",columns=["event_id","site_id","target","model","validation","observed","predicted"])
    ref=read(V412/"V412_ALL_MODEL_PERFORMANCE.csv").set_index(["target","validation","model"])
    rows=[]
    assert not q.duplicated(["target","validation","model","event_id"]).any()
    for key,part in q.groupby(["target","validation","model"]):
        m=metrics(part.observed,part.predicted)
        r=ref.loc[key]
        compare("V412 pooled " + "/".join(key),[m[k] for k in ("n_events","R2","RMSE","MAE","target_variance")],
                r[["n_events","R2","RMSE","MAE","target_variance"]])
        rows.append(dict(target=key[0],scope=key[1],model=key[2],n_sites=part.site_id.nunique(),**m))
    csv("V412_REPLAYED_PERFORMANCE",rows)
