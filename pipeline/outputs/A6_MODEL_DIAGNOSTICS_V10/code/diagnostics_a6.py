"""Use frozen labels/splits/predictions for temperature, shift and error diagnostics."""
from core_a6 import *

THERMAL_FIELDS = {
    "E1":["PRE","POST","FD_PRE","FD_POST","n_pre","n_post"],
    "E2":["PRE","POST","FD_PRE","FD_POST","C0_PRE","C0_POST","FD_change","C0_change","n_pre","n_post"],
    "E3":["PRE","POST","DAY_PRE","DAY_POST","NIGHT_PRE","NIGHT_POST","DAY_change","NIGHT_change","n_pre","n_post"],
}


def thermal_components(f):
    a=read(A5/"A5_EVENT_PLATFORM_STAGE_DATA.parquet",
           filters=[("phase","==","POST4_10"),("supported","==",True)],
           columns=["event_id","site_id","endpoint","source","pre_day","post_day","pre_night","post_night",
                    "pre_D","post_D","day_change_C","night_change_C","pre_n_date","post_n_date","value_C"])
    c=read(A3/"A3_E2_PRIMARY_COMMON_DATE_KEYS.parquet",
           columns=["event_id","site_id","source","relative_day","FD","C0"])
    assert not c.duplicated(["event_id","source","relative_day"]).any()
    ix=["event_id","site_id","source"]
    c=c.assign(window=np.where(c.relative_day.lt(0),"PRE","POST"))
    a2=c.groupby(ix+["window"]).agg(FD=("FD","mean"),C0=("C0","mean"),n=("relative_day","size")).unstack("window")
    a2.columns=[f"{x}_{y}" for x,y in a2.columns]
    a2=a2.reset_index().rename(columns={"n_PRE":"n_pre","n_POST":"n_post"})
    a2=a2.assign(PRE=a2.FD_PRE-a2.C0_PRE, POST=a2.FD_POST-a2.C0_POST,
                 FD_change=a2.FD_POST-a2.FD_PRE,C0_change=a2.C0_POST-a2.C0_PRE)
    a2["value_C"]=a2.FD_change-a2.C0_change
    original=read(V49/"V49_E2_EVENT_LEVEL.parquet",filters=[("endpoint","==","E2"),("analysis","==","MAIN_COMMON_MIN1"),
                                                           ("source","in",["TERRA","AQUA"])])
    old=original[original.value.notna()].set_index(ix).loc[pd.MultiIndex.from_frame(a2[ix])]
    compare("A3 E2 FD+C0 common dates reproduce frozen V49 platform endpoints",
            a2[["FD_PRE","FD_POST","C0_PRE","C0_POST","n_pre","n_post","value_C"]],
            old[["event_pre_mean","event_post_mean","control_pre_mean","control_post_mean",
                 "n_common_pre","n_common_post","value"]])
    check("A3 qualified E2 platform coverage",len(a2)==original.value.notna().sum(),len(a2),original.value.notna().sum())
    a1=a[a.endpoint.eq("E1")].rename(columns={"pre_day":"FD_PRE","post_day":"FD_POST","pre_n_date":"n_pre","post_n_date":"n_post"})
    a1=a1.assign(PRE=a1.FD_PRE,POST=a1.FD_POST)
    a3=a[a.endpoint.eq("E3")].rename(columns={"pre_day":"DAY_PRE","post_day":"DAY_POST",
          "pre_night":"NIGHT_PRE","post_night":"NIGHT_POST","pre_D":"PRE","post_D":"POST",
          "day_change_C":"DAY_change","night_change_C":"NIGHT_change","pre_n_date":"n_pre","post_n_date":"n_post"})
    out=[]
    for end, q in zip(ENDPOINTS,[a1,a2,a3]):
        vals=THERMAL_FIELDS[end]
        assert not q.duplicated(["event_id","source"]).any()
        ep=q.assign(Terra=q.source.eq("TERRA"),Aqua=q.source.eq("AQUA"))
        agg=ep.groupby(["event_id","site_id"],as_index=False).agg(
            **{v:(v,"sum" if v in ["n_pre","n_post"] else "mean") for v in ["value_C",*vals]},
            n_platforms=("source","size"),Terra=("Terra","any"),Aqua=("Aqua","any"))
        agg["platforms"]=np.select([agg.Terra&agg.Aqua,agg.Terra],["Both","Terra only"],default="Aqua only")
        agg["endpoint"]=end
        roster=f[f["target_"+end].notna()].set_index("event_id")
        assert set(agg.event_id)==set(roster.index)
        compare(end+" reconstructed phases match target levels",agg.value_C,roster.loc[agg.event_id,"target_"+end])
        compare(end+" reconstructed POST minus PRE identity",agg.POST-agg.PRE,agg.value_C)
        out.append(agg)
    result=pd.concat(out,ignore_index=True)
    parquet("EVENT_THERMAL_COMPONENTS",result)
    return result


def profile(v):
    a=np.asarray(v,dtype=float)
    a=a[np.isfinite(a)]
    if len(a)==0:
        return dict(n_valid=0,missing_fraction=1 if len(v) else np.nan)
    ps=np.quantile(a,[0,.01,.05,.25,.5,.75,.95,.99,1])
    return dict(n_valid=len(a),missing_fraction=1-len(a)/len(v),mean=a.mean(),sd=a.std(),IQR=ps[5]-ps[3],
                p_min=ps[0],p01=ps[1],p05=ps[2],p25=ps[3],median=ps[4],p75=ps[5],p95=ps[6],p99=ps[7],p_max=ps[8],
                negative_fraction=np.mean(a<0),positive_fraction=np.mean(a>0),zero_fraction=np.mean(a==0))


def pair_shift(a,b):
    at, bt = profile(a), profile(b)
    sd=np.sqrt((at.get("sd",np.nan)**2+bt.get("sd",np.nan)**2)/2)
    v=np.asarray(b,dtype=float)
    v=v[np.isfinite(v)]
    in_range=at["n_valid"]>0 and len(v)>0
    return {**{f"train_{k}":x for k,x in at.items()},**{f"test_{k}":x for k,x in bt.items()},
            "SMD":(bt["mean"]-at["mean"])/sd if sd>0 else np.nan,
            "test_outside_train_minmax":np.mean((v<at["p_min"])|(v>at["p_max"])) if in_range else np.nan,
            "test_outside_train_p01_p99":np.mean((v<at["p01"])|(v>at["p99"])) if in_range else np.nan}


def drift(splits, f, proc, thermal, groups):
    attrs=read(A2/"A2_EVENT_CALENDAR_STAGE_COUNTS.parquet",
               columns=["event_id","tSM_month","lag_days","lag_group","lc_igbp_mode"])
    rows=[]
    for end in ENDPOINTS:
        mat=f.merge(proc[proc.endpoint.eq(end)].drop(columns="endpoint"),on="event_id",validate="one_to_one")
        t=thermal[thermal.endpoint.eq(end)].drop(columns=["endpoint","site_id"])
        mat=mat.merge(t,on="event_id",validate="one_to_one").merge(attrs,on="event_id",validate="one_to_one").set_index("event_id")
        for (ep,scope,fold), part in splits.items():
            if ep!=end:
                continue
            tr=mat.loc[part.loc[part.role.eq("train"),"event_id"]]
            te=mat.loc[part.loc[part.role.eq("test"),"event_id"]]
            meta=dict(endpoint=end,scope=scope,fold=fold,train_n_events=len(tr),test_n_events=len(te),
                      train_n_sites=tr.site_id.nunique(),test_n_sites=te.site_id.nunique(),
                      train_n_blocks=tr[BLOCK].nunique(),test_n_blocks=te[BLOCK].nunique())
            vargroups={g:cols for g,cols in groups.items()}
            vargroups.update(target=["target_"+end],thermal=THERMAL_FIELDS[end],hydrology=["lag_days"])
            categories=["platforms","lc_igbp_mode","lc_prior_igbp_mode","event_year","tSM_month","lag_group",BLOCK]
            for g,cols in vargroups.items():
                for c in cols:
                    if c=="lc_prior_igbp_mode":
                        continue
                    rows.append(dict(**meta,measure_type="numeric",group=g,variable=c,**pair_shift(tr[c],te[c])))
            for col in categories:
                a,b=tr[col].astype("object").fillna("MISSING"),te[col].astype("object").fillna("MISSING")
                for v in sorted(set(a)|set(b),key=str):
                    af,bf=a.eq(v),b.eq(v)
                    m=pair_shift(af,bf)
                    rows.append(dict(**meta,measure_type="category_indicator",group="composition",variable=col,
                                     category=str(v),train_count=int(af.sum()),test_count=int(bf.sum()),**m))
    csv("TARGET_AND_COVARIATE_SHIFT",rows)


def paired_increments(wide):
    archived=read(V411/"V411_PAIRED_INCREMENTAL_BLOCK_CI.csv")
    rows, snapshots=[],[]
    for (end,scope), q in wide.groupby(["endpoint","validation"]):
        p=register(V411/f"performance_bootstrap/{end}_{scope}_block_draws.npz")
        with np.load(p,allow_pickle=True) as data:
            blocks, ix, seed=data["block_ids"],data["draws"],int(data["seed"])
        assert list(blocks)==sorted(q[BLOCK].unique()) and ix.shape==(1000,len(blocks))
        assert np.array_equal(ix,np.random.default_rng(seed).integers(0,len(blocks),size=ix.shape))
        y=q.observed
        a,b=y-q.A,y-q.B
        stat=q.assign(y=y,yy=y*y,aa=a*a,bb=b*b,absa=abs(a),absb=abs(b),n=1)
        ss=stat.groupby(BLOCK)[["n","y","yy","aa","bb","absa","absb"]].sum().loc[blocks].to_numpy()[ix].sum(axis=1)
        n, ys, yy, aa, bb, ea, eb=ss.T
        adj=yy-ys*ys/n
        res={"delta_R2_B_minus_A":(aa-bb)/adj,"delta_MSE_B_minus_A":(bb-aa)/n,
             "delta_RMSE_B_minus_A":np.sqrt(bb/n)-np.sqrt(aa/n),"delta_MAE_B_minus_A":(eb-ea)/n}
        m0,m1=metrics(y,q.A),metrics(y,q.B)
        for k,m in res.items():
            metric=k.split("_")[1]
            val=m1[metric]-m0[metric]
            l,h=np.quantile(m,[.025,.975])
            rows.append(dict(endpoint=end,scope=scope,measure=k,estimate=val,ci_low=l,ci_high=h,n_events=len(q),
                             n_sites=q.site_id.nunique(),n_blocks=len(blocks),replicates=len(ix),seed=seed,
                             interval="paired percentile 95% fixed 200 km blocks"))
            if metric=="R2":
                record=archived[archived.endpoint.eq(end)&archived.validation.eq(scope)&
                                archived.contrast.eq("contemporaneous_process_LGB")].iloc[0]
                compare(f"{end} {scope} archived Track B minus A R²",[val,l,h],[record.delta_R2,record.CI_low,record.CI_high])
        snapshots.append(pd.DataFrame(dict(endpoint=end,scope=scope,draw=np.arange(len(ix)),**res)))
    parquet("PAIRED_TRACK_BOOTSTRAP_DRAWS",pd.concat(snapshots,ignore_index=True))
    return rows


def components_and_performance(wide, splits, f):
    rows, subgroup, comp = [], [], []
    for (end,scope), q in wide.groupby(["endpoint","validation"]):
        for track in MODELS:
            p=q[track]
            y=q.observed
            m=metrics(y,p)
            base={}
            for (ee,ss,fo), cut in splits.items():
                if (ee,ss)==(end,scope):
                    tr=cut[cut.role.eq("train")]
                    assert tr.event_id.is_unique
                    base[str(fo)]=f.set_index("event_id").loc[tr.event_id,"target_"+end].mean()
            reference=q.fold.astype(str).map(base)
            ref_mse=np.mean((y-reference)**2)
            rows.append(dict(endpoint=end,scope=scope,track=track,model=MODELS[track],n_sites=q.site_id.nunique(),
                             n_blocks=q[BLOCK].nunique(),year_min=q.event_year.min(),year_max=q.event_year.max(),
                             n_Terra_only=q.platforms.eq("Terra only").sum(),n_Aqua_only=q.platforms.eq("Aqua only").sum(),
                             n_both=q.platforms.eq("Both").sum(),train_mean_baseline_MSE=ref_mse,
                             skill_vs_fold_training_mean=1-m["MSE"]/ref_mse,**m))
            if scope=="spatial":
                ids=wide[(wide.endpoint==end)&wide.validation.eq("temporal_reused")].event_id
                h=q[q.event_id.isin(ids)]
                rows.append(dict(endpoint=end,scope="spatial_OOF_on_historical_evaluation_IDs",
                                 track=track,model=MODELS[track],n_sites=h.site_id.nunique(),n_blocks=h[BLOCK].nunique(),
                                 year_min=h.event_year.min(),year_max=h.event_year.max(),**metrics(h.observed,h[track])))
            for fields in [["event_year"],["platforms"], ["event_year","platforms"],[BLOCK]]:
                for name,g in q.groupby(fields if len(fields)>1 else fields[0],sort=True):
                    label=name if len(fields)>1 else (name,)
                    subgroup.append(dict(endpoint=end,scope=scope,track=track,group_by="+".join(fields),
                                         **dict(zip(fields,label)),n_sites=g.site_id.nunique(),n_blocks=g[BLOCK].nunique(),
                                         **metrics(g.observed,g[track])))
        for v in ("observed","A","B"):
            h=q[v]-q[v].mean()
            cov=lambda a: np.mean(h*(a-a.mean()))
            ca, cb, cy=cov(q.PRE),cov(q.POST),cov(q.observed)
            compare(f"{end} {scope} {v} Cov(P, Y) identity",[cy],[cb-ca])
            for c in ["observed",*[v for v in THERMAL_FIELDS[end] if v not in ["n_pre","n_post"]]]:
                s=q[c]
                comp.append(dict(endpoint=end,scope=scope,input=v,component=c,n_events=len(q),n_sites=q.site_id.nunique(),
                                 n_blocks=q[BLOCK].nunique(),pearson_r=h.corr(s),covariance_C2=cov(s),
                                 pre_signed_covariance_C2=-ca,post_signed_covariance_C2=cb,
                                 target_covariance_C2=cy,var_pre_C2=q.PRE.var(ddof=0),var_post_C2=q.POST.var(ddof=0),
                                 cov_pre_post_C2=np.mean((q.PRE-q.PRE.mean())*(q.POST-q.POST.mean()))))
    csv("PREDICTIVE_ERROR_DECOMPOSITION",rows)
    csv("YEAR_PLATFORM_PERFORMANCE",subgroup)
    csv("PRE_POST_COMPONENT_DIAGNOSTICS",comp)


def diagnose(a,splits,f,p,t,groups):
    key=["event_id","site_id","event_year","block_200km","endpoint","validation","fold","observed"]
    paired=a.pivot(index=key,columns="track",values="predicted").reset_index().rename_axis(columns=None)
    check("Track A and B have the same events, labels and folds",paired[["A","B"]].notna().all().all(),
          len(paired),len(a)//2)
    paired=paired.merge(t,on=["endpoint","event_id","site_id"],validate="many_to_one")
    assert len(paired)*2==len(a)
    compare("Paired heldout observations match temperature reconstruction",paired.observed,paired.value_C)
    parquet("EVENT_PREDICTION_DIAGNOSTICS",paired)
    components_and_performance(paired,splits,f)
    csv("PAIRED_TRACK_INCREMENTS",paired_increments(paired))
    drift(splits,f,p,t,groups)
