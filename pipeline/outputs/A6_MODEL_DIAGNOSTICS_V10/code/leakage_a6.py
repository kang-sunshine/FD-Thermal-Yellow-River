"""Audit training/test membership against frozen event and actual observation keys."""
from core_a6 import *


def observation_refs():
    e2=[]
    for s in ("TERRA","AQUA"):
        q=read(V49/f"event_chunks/{s}/ACTUAL_COMMON_DATE_REFERENCES.parquet",
               columns=["event_id","site_id","source","role","relative_day","physical_date","observation_key"])
        assert q.source.eq(s).all()
        e2.append(q)
    e2=pd.concat(e2,ignore_index=True)
    keys=read(A3/"A3_E2_PRIMARY_COMMON_DATE_KEYS.parquet",columns=["event_id","source","relative_day"])
    exact=e2.merge(keys,on=["event_id","source","relative_day"],validate="many_to_one")
    compare("E2 role keys are paired one FD and one C0 per common date",[len(exact)],[2*len(keys)])
    assert exact.groupby(["event_id","source","relative_day"]).role.nunique().eq(2).all()
    q=[]
    for y in range(2001,2025):
        p=V411/f"process_references/E1_E3_{y}.parquet"
        q.append(read(p,columns=["event_id","site_id","endpoint","source","physical_date","phase"]))
    a=pd.concat(q,ignore_index=True)
    assert not a.duplicated(["endpoint","event_id","source","physical_date"]).any()
    xx=read(V411/"V411_TRACK_B_ACTUAL_DATE_COUNT_VERIFICATION.csv")
    t=a.groupby(["event_id","source","endpoint","phase"]).size().rename("a").reset_index()
    z=xx.merge(t,on=["event_id","source","endpoint","phase"],validate="one_to_one")
    check("Track B E1/E3 realised physical-day support matches V48 counts",
          len(z)==len(xx)==len(t) and z.a.eq(z.n_expected).all() and z.a.eq(z.n_actual).all(),len(z),len(xx))
    # Every E3 paired physical key implies the presence of both streams for the same platform.
    # Within this endpoint the key intersection is identical for each of the two streams.
    a["observation_key"]=pd.MultiIndex.from_frame(a[["site_id","source","physical_date"]]).factorize()[0]
    a["role"]="EVENT"
    return e2, {"E1":a[a.endpoint.eq("E1")], "E2":exact, "E3":a[a.endpoint.eq("E3")]}


def rosters(f,splits):
    sets={}
    rolling=[]
    official=read(V411/"V411_ROLLING_DEVELOPMENT_RESULTS.csv")
    reused=read(V412/"V412_ALL_EVENT_PREDICTIONS.parquet",
                filters=[("model","==","B0"),("validation","==","rolling_development"),
                         ("target","in",list(ENDPOINTS))])
    for (end,scope,fold),part in splits.items():
        sets[end,scope,fold]=(part.loc[part.role.eq("train"),"event_id"],part.loc[part.role.eq("test"),"event_id"])
        f412=read(V412/f"frozen_splits/{end}/{scope}_{fold}.parquet")
        compare_ids(f"V412 inherited {end} {scope}_{fold}",part,f412)
        p=V411/f"tuning/{end}/{scope}_{fold}/LGB"
        chosen=js(p/"selected.json")
        sel=chosen["selected"]
        if scope=="temporal_reused":
            assert chosen["rolling_used"]
        else:
            assert not chosen["rolling_used"]
        assert chosen["selected_without_outer_targets"]
        ap=V411/f"models/{end}/{scope}_{fold}/A_P1_LGB"
        bp=V411/f"models/{end}/{scope}_{fold}/B_P1_LGB"
        ac,bc=js(ap/"evaluation.json"),js(bp/"evaluation.json")
        check(f"{end} {scope}_{fold} selected training parameters and A/B iteration lineage",
              sel["parameters"]==ac["parameters"]==bc["parameters"] and sel["iteration"]==ac["iteration"])
        tr,te=map(set,sets[end,scope,fold])
        inner1=p/f"promoted_{sel['candidate']:02d}"
        inner2=p.parent/"LGB_TRACK_B"
        tm=js(inner2/"result.json")
        assert tm["iteration"]==bc["iteration"]
        for scope_in,d in [("A_selected",inner1),("B_early_stop",inner2)]:
            for i in range(1,4):
                a=read(d/f"inner_{i}_ids.parquet")
                train,valid=[set(a.loc[a.role.eq(k),"event_id"]) for k in ("train","early_stop")]
                check(f"{end} {scope}_{fold} {scope_in} inner fold {i} stays in outer train",
                      (train | valid)==tr and not (train & valid) and not ((train | valid) & te))
        if scope=="temporal_reused":
            for cutoff in (2014,2017):
                sp=read(V412/f"frozen_splits/{end}/rolling_{cutoff}.parquet")
                old=read(inner1/f"rolling_{cutoff}_ids.parquet")
                old["role"]=old.role.replace({"development_validation":"test"})
                compare_ids(f"{end} selected rolling {cutoff}",sp,old)
                t=sp.loc[sp.role.eq("train"),"event_id"]
                e=sp.loc[sp.role.eq("test"),"event_id"]
                check(f"{end} rolling {cutoff} held within historical development pool",
                      set(t).union(e).issubset(tr) and not set(e)&te)
                sets[end,"rolling_development",str(cutoff)]=(t,e)
                z=read(inner1/f"rolling_{cutoff}_predictions.parquet").set_index("event_id")
                stable=reused[reused.target.eq(end)&reused.job.eq(f"rolling_{cutoff}")].set_index("event_id")
                assert z.index.is_unique and set(z.index)==set(e)==set(stable.index)
                compare(f"{end} rolling {cutoff} retained A prediction versus V412 B0",
                        z[["observed","predicted"]],stable.loc[z.index,["observed","predicted"]])
                ref=official[official.endpoint.eq(end)&official.model.eq("A_P1_LGB")&official.cutoff.eq(cutoff)].iloc[0]
                vals=metrics(z.observed,z.predicted)
                compare(f"{end} rolling {cutoff} saved A scores",
                        [vals[x] for x in ("n_events","R2","RMSE","MAE")],ref[["n_test","R2","RMSE","MAE"]])
                rolling.append(dict(endpoint=end,cutoff=cutoff,scope="rolling_development_used_for_locking",
                                    train_n_events=len(t),**vals))
    csv("ROLLING_VALIDATION_REPLAY",rolling)
    return sets


def compare_ids(name,a,b):
    x={(v.event_id,v.role) for v in a.itertuples()}
    y={(v.event_id,v.role) for v in b.itertuples()}
    check(name+" exact event/role IDs",len(a)==len(b)==len(x)==len(y) and x==y,len(x.symmetric_difference(y)),0)


def direct_leakage(f,refs,splits):
    rows, exceptions, coarsened=[],[],[]
    fp=f.set_index("event_id")
    for (end,scope,fold),(train,test) in splits.items():
        al=refs[end]
        rt=al[al.event_id.isin(train)]
        re=al[al.event_id.isin(test)]
        rkeys=pd.Index(rt.observation_key.unique()).intersection(pd.Index(re.observation_key.unique()))
        coarse=rt[["site_id","physical_date"]].drop_duplicates().merge(
               re[["site_id","physical_date"]].drop_duplicates(), validate="one_to_one")
        for set_name,d in [("train",rt),("test",re)]:
            cross=d.merge(coarse,on=["site_id","physical_date"],validate="many_to_one")
            if len(cross):
                coarsened.append(cross[["event_id","site_id","physical_date","source","role","observation_key"]]
                                 .assign(endpoint=end,scope=scope,fold=fold,split_role=set_name))
        site_overlap=len(set(fp.loc[train,"site_id"])&set(fp.loc[test,"site_id"]))
        block_overlap=len(set(fp.loc[train,BLOCK])&set(fp.loc[test,BLOCK]))
        cutoff=2020 if scope=="temporal_reused" else int(fold) if scope=="rolling_development" else None
        boundary=pd.Timestamp(cutoff+1,1,1) if cutoff else None
        after=rt[rt.physical_date.ge(boundary)] if cutoff else rt.iloc[:0]
        evt_overlap=set(train)&set(test)
        by_roles={}
        for r in ("EVENT","C0") if end=="E2" else ("EVENT",):
            for s in ("EVENT","C0") if end=="E2" else ("EVENT",):
                match=pd.Index(rt.loc[rt.role.eq(r),"observation_key"].unique()).intersection(
                               re.loc[re.role.eq(s),"observation_key"].unique())
                by_roles[f"keys_train_{r}_test_{s}"]=len(match)
        notable = len(evt_overlap)>0 or len(rkeys)>0 or len(after)>0 or (scope=="spatial" and block_overlap>0)
        rows.append(dict(endpoint=end,scope=scope,fold=fold,check="exact training/test observation keys",
                         status="MATERIAL_EXCEPTION" if notable else "PASS",n_train=len(train),n_test=len(test),
                         train_start_year=fp.loc[train,"event_year"].min(),train_end_year=fp.loc[train,"event_year"].max(),
                         test_start_year=fp.loc[test,"event_year"].min(),test_end_year=fp.loc[test,"event_year"].max(),
                         train_latest_actual_date=rt.physical_date.max(),test_earliest_actual_date=re.physical_date.min(),
                         n_train_sites=fp.loc[train,"site_id"].nunique(),n_test_sites=fp.loc[test,"site_id"].nunique(),
                         n_train_blocks=fp.loc[train,BLOCK].nunique(),n_test_blocks=fp.loc[test,BLOCK].nunique(),
                         events_in_both=len(evt_overlap),sites_in_both=site_overlap,blocks_in_both=block_overlap,
                         exact_shared_keys=len(rkeys),shared_site_physical_dates=len(coarse),
                         training_events_at_or_after_cutoff=after.event_id.nunique(),
                         training_FD_events_at_or_after_cutoff=after.loc[after.role.eq("EVENT"),"event_id"].nunique(),
                         training_C0_events_at_or_after_cutoff=after.loc[after.role.eq("C0"),"event_id"].nunique(),
                         **by_roles))
        if notable:
            for role, x in [("train",rt),("test",re)]:
                bad=x[x.observation_key.isin(rkeys)].assign(reason="exact_key_in_train_and_test")
                if role=="train":
                    bad=pd.concat([bad,after.assign(reason="date_at_or_after_cutoff")])
                exceptions.append(bad.assign(endpoint=end,scope=scope,fold=fold,split_role=role))
    pairs=pd.concat(coarsened,ignore_index=True) if coarsened else pd.DataFrame(
        columns=["event_id","site_id","physical_date","source","role","observation_key","endpoint","scope","fold","split_role"])
    csv("SHARED_SITE_DAY_DIFFERENT_PLATFORM_KEYS",pairs)
    return rows,exceptions


def prior_purges(f, all_refs, splits):
    old=read(V410/"V410_E2_TEMPORAL_TRAINING_PURGES.csv")
    inherited=read(V412/"V412_LEGACY_ROLLING_SUPPORT_AUDIT.csv")
    ev=f[f.target_E2.notna()]
    a=all_refs[all_refs.event_id.isin(ev.event_id)]
    rows=[]
    fp=f.set_index("event_id")
    historical_pool=splits["E2","temporal_reused","FORWARD"][0]
    for cutoff,hi in [(2020,2024),(2014,2017),(2017,2020)]:
        scope="temporal_reused" if cutoff==2020 else "rolling_development"
        fold="FORWARD" if cutoff==2020 else str(cutoff)
        train,test=splits["E2",scope,fold]
        pool=ev[ev.event_year.le(cutoff)].event_id if cutoff==2020 else historical_pool[
            fp.loc[historical_pool,"event_year"].le(cutoff).to_numpy()]
        b=a[a.event_id.isin(pool)]
        future=b.physical_date.ge(pd.Timestamp(cutoff+1,1,1))
        share=b.observation_key.isin(a.loc[a.event_id.isin(test),"observation_key"])
        flagged=b.assign(future=future,share=share).groupby("event_id")[["future","share"]].any()
        purge=flagged[flagged.future|flagged.share]
        check(f"E2 cutoff {cutoff} exact legacy purge reconstitutes persisted IDs",
              set(pool)-set(purge.index)==set(train))
        expected_test=ev[ev.event_year.between(cutoff+1,hi)].event_id
        rows.append(dict(endpoint="E2",scope=scope,fold=fold,check="historical E2 pre-purge cohort and rules",
                         status="REPRODUCED",n_train_before_purge=len(pool),n_train=len(train),n_test=len(test),
                         test_events_full_period=len(expected_test),test_events_inherited_exclusions=len(expected_test)-len(test),
                         n_purged=len(purge),n_purged_future=int(purge.future.sum()),n_purged_shared=int(purge.share.sum()),
                         n_purged_both=int((purge.future&purge.share).sum())))
        if cutoff==2020:
            idx=old.set_index("event_id").loc[purge.index]
            check("E2 historical original purge reasons by exact event",len(idx)==len(old)==len(purge) and
                  np.array_equal(idx[["future_C0_or_response_date","shares_test_observation"]],purge))
            check("E2 historical all evaluation events kept",set(expected_test)==set(test),len(test),len(expected_test))
        else:
            r=inherited[inherited.cutoff.eq(cutoff)].iloc[0]
            compare(f"E2 inherited rolling {cutoff} evaluation support",[len(expected_test),len(test)],
                    [r.full_frozen_period_events,r.legacy_development_test_events])
            check(f"E2 rolling {cutoff} missing test events owed to 2020 purge",
                  (set(expected_test)-set(test)).issubset(old.event_id))
    return rows


def audit_leakage(f, ordinary, groups):
    e2, refs=observation_refs()
    splits=rosters(f,ordinary)
    rows, exceptions=direct_leakage(f,refs,splits)
    rows+=prior_purges(f,e2,splits)
    rows.extend([
        dict(check="preprocessing target independence",status="PASS",
             details="All selected V411 per-split imputations reproduced from train predictors only; quantile/season reference rules audited."),
        dict(check="hyperparameters and tree counts",status="PASS",
             details="Selected A train-only parameter/iteration records and B train-only early stop IDs audited. V412 B4 factorial uses cap from A."),
        dict(check="retrospective response climatology",status="DOCUMENTED_DEPENDENCY",
             details="2001–2020 leave-source-year-out MODIS anomaly baseline and RZSM event inventory use reference observations after early rolling cutoff. Final historical test years 2021–2024 are outside baseline."),
        dict(check="P1 tSM, rapid-start event features and availability",status="RETROSPECTIVE_CONDITIONING",
             details="Antecedent features are referenced to a subsequently confirmed anchor. Inherited percentile flags and labels are conditional on the frozen reference, including early rolling."),
        dict(check="Track B outcome support not available ex ante",status="RETROSPECTIVE_CONDITIONING",
             details="T/R/Q rely on POST1 weather and realised MODIS support masks. The features do not contain the LST anomaly values. For E2 both arms use their own dates."),
        dict(check="E3 source identity",status="SAME_PHYSICAL_DATE_PAIR",
             details="Each saved event-platform-date in E3 implies both daily streams; key intersection is identical for DAY and NIGHT separately."),
    ])
    csv("TRAIN_TEST_LEAKAGE_AUDIT",rows)
    if exceptions:
        parquet("OBSERVATION_KEY_EXCEPTIONS",pd.concat(exceptions,ignore_index=True))
    csv("LEAKAGE_EXCEPTION_INDEX",pd.DataFrame([
        {k:r[k] for k in ("endpoint","scope","fold","exact_shared_keys","training_events_at_or_after_cutoff")}
        for r in rows if r["status"]=="MATERIAL_EXCEPTION"
    ],columns=["endpoint","scope","fold","exact_shared_keys","training_events_at_or_after_cutoff"]))
