"""Frozen Primary/MIN3 support, common-block inference and E1 diagnostics."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parent
A2=ROOT/"A2_PRE_HYDROLOGICAL_STAGE_V10"
sys.path.insert(0,str(A2/"code"))
from core_a2 import V42,V47,V48,V49,PHASE,REL,PRE,POST,PLATFORMS,days,date_at,sha,ORIGIN
V411=ROOT/"V411_MODEL_OPTIMIZATION"
SEED,B=20261024,1000
BLOCK="block_200km"
KEY=["event_id","source"]
EPS=1e-10
NAMES=["FD_PRE","FD_POST1","C0_PRE","C0_POST1","FD_change","C0_change","value"]


def save(name,frame):
    pd.DataFrame(frame).to_csv(OUT/name,index=False,encoding="utf-8-sig")


def parquet(name,frame):
    frame.to_parquet(OUT/name,index=False,compression="zstd")


def common_draws():
    with np.load(V49/"V49_BLOCK200_E2_MAIN_COMMON_MIN1_DRAWS.npz") as f:
        ids,ix=f["cluster_ids"],f["cluster_indices"]
    assert np.array_equal(ix,np.random.default_rng(SEED).integers(0,len(ids),size=ix.shape))
    return pd.Index(ids),counts(ix,len(ids))


def counts(ix,n):
    w=np.zeros(ix.shape,dtype=np.int16)
    for i,x in enumerate(ix):
        w[i]=np.bincount(x,minlength=n)
    return w


def draws(data,field,ids,w):
    x=data.groupby(BLOCK)[field].agg(["sum","count"]).reindex(ids,fill_value=0)
    den=w@x["count"].to_numpy()
    return np.divide(w@x["sum"].to_numpy(),den,out=np.full(len(w),np.nan),where=den>0)


def ci(d,n):
    x=d[np.isfinite(d)]
    lo,hi=np.quantile(x,[.025,.975]) if n>=5 and len(x) else (np.nan,np.nan)
    return dict(ci_low=lo,ci_high=hi,bootstrap_finite=len(x),bootstrap_draws=B,seed=SEED,block_km=200,
                interval="POINTWISE_PERCENTILE95" if n>=5 else "POINT_ONLY_LT5_BLOCKS")


def support(e):
    return dict(n_events=len(e),n_sites=e.site_id.nunique(),n_blocks=e[BLOCK].nunique(),
                n_event_platforms=int(e.n_EP.sum()),n_Terra_only=int((e.TERRA&~e.AQUA).sum()),
                n_Aqua_only=int((e.AQUA&~e.TERRA).sum()),n_both=int((e.TERRA&e.AQUA).sum()),
                n_Terra_EP=int(e.TERRA.sum()),n_Aqua_EP=int(e.AQUA.sum()),
                PRE_date_refs=int(e.n_pre.sum()),POST1_date_refs=int(e.n_post.sum()))


def event_equal(p):
    assert not p.duplicated(KEY).any()
    cols=[k for k in NAMES if k in p]
    return p.assign(TERRA=p.source.eq("TERRA"),AQUA=p.source.eq("AQUA")).groupby(
        ["event_id","site_id",BLOCK],as_index=False,sort=True).agg(
        **{c:(c,"mean") for c in cols},n_EP=("source","size"),n_pre=("n_pre","sum"),
        n_post=("n_post","sum"),TERRA=("TERRA","any"),AQUA=("AQUA","any"))


def events():
    c=pd.read_parquet(A2/"A2_EVENT_CALENDAR_STAGE_COUNTS.parquet")
    c0=pd.read_parquet(V49/"V49_FROZEN_C0_EVENT_REGISTRY.parquet",
                       columns=["event_id","site_id","anchor","control_anchor","control_id","control_year"])
    rank=pd.read_csv(V42/"ACTUAL_MODIS_DEMAND/V42_FIXED_C0_CANDIDATES_AND_RANK1.csv")
    rank=rank[rank.reference_type.eq("C0")&rank["rank"].eq(1)]
    assert len(c)==_fd_config.expected("selected_events") and c.event_id.is_unique and len(c0)==len(rank)==_fd_config.expected("rank_one_references") and not rank.selection_uses_LST.any()
    matched=c0.merge(rank,on=["event_id","site_id"],validate="one_to_one",suffixes=("","_source"))
    assert len(matched)==_fd_config.expected("rank_one_references") and matched.anchor.eq(pd.to_datetime(matched.event_anchor)).all()
    assert matched.control_anchor.eq(pd.to_datetime(matched.control_anchor_source)).all()
    q=c.merge(c0,on=["event_id","site_id"],how="left",validate="one_to_one")
    assert q.loc[q.control_id.notna(),"tSM"].eq(q.loc[q.control_id.notna(),"anchor"]).all()
    return q


def reference_support(ev):
    frames=[]
    for s in PLATFORMS:
        q=pd.read_parquet(V49/f"event_chunks/{s}/ACTUAL_COMMON_DATE_REFERENCES.parquet")
        assert q.source.eq(s).all()
        idx=["event_id","site_id","source","relative_day"]
        assert not q.duplicated(idx+["role"]).any()
        e=q[q.role.eq("EVENT")]
        c=q[q.role.eq("C0")][idx+["physical_date","event_anomaly_C","control_anomaly_C"]]
        q=e.merge(c,on=idx,suffixes=("_FD","_C0"),validate="one_to_one")
        assert len(q)*2==len(e)+len(c) and len(q)==len(e)==len(c)
        assert q.relative_day.isin(REL).all()
        for field in ("event_anomaly_C","control_anomaly_C"):
            assert q[field+"_FD"].eq(q[field+"_C0"]).all()
        q=q.merge(ev[["event_id","site_id",BLOCK,"control_id","tSM","control_anchor","eid"]],
                  on=["event_id","site_id"],validate="many_to_one")
        pdays=pd.to_timedelta(q.relative_day,unit="D")
        assert q.physical_date_FD.eq(q.tSM+pdays).all() and q.physical_date_C0.eq(q.control_anchor+pdays).all()
        frames.append(q[["event_id","site_id","source",BLOCK,"control_id","eid","relative_day",
                        "physical_date_FD","physical_date_C0","event_anomaly_C_FD","control_anomaly_C_C0"]]
                      .rename(columns={"event_anomaly_C_FD":"FD","control_anomaly_C_C0":"C0"}))
    return pd.concat(frames,ignore_index=True)


def platform_stage(ref):
    group=["event_id","site_id","source",BLOCK,"control_id","eid"]
    phase=np.where(ref.relative_day.lt(0),"PRE","POST1")
    d=ref.assign(phase=phase).groupby(group+["phase"]).agg(FD=("FD","mean"),C0=("C0","mean"),
                                                         n=("relative_day","size")).unstack("phase")
    d.columns=[a+"_"+b for a,b in d.columns]
    d=d.reset_index().rename(columns={"n_PRE":"n_pre","n_POST1":"n_post"})
    d["FD_change"]=d.FD_POST1-d.FD_PRE
    d["C0_change"]=d.C0_POST1-d.C0_PRE
    d["value"]=d.FD_change-d.C0_change
    assert d.n_pre.ge(1).all() and d.n_post.ge(1).all()
    return d


def frozen_effect(estim):
    p=pd.read_parquet(V49/"V49_SATELLITE_EVENT_EFFECTS.parquet",filters=[("endpoint","=","E2"),("analysis","=",estim)])
    return p.rename(columns={"n_common_pre":"n_pre","n_common_post":"n_post","event_pre_mean":"FD_PRE",
                             "event_post_mean":"FD_POST1","control_pre_mean":"C0_PRE","control_post_mean":"C0_POST1",
                             "event_change":"FD_change","control_change":"C0_change"})


def verify_level(a,b):
    assert not a.duplicated(KEY).any() and not b.duplicated(KEY).any()
    a=a.set_index(KEY).sort_index()
    b=b.set_index(KEY).sort_index()
    assert a.index.equals(b.index)
    for f in ["site_id","control_id","n_pre","n_post"]:
        assert np.array_equal(a[f],b[f]),f
    err=np.max(np.abs(a[NAMES].to_numpy()-b[NAMES].to_numpy()))
    assert err<EPS,err
    return float(err)


def distributions(p,window):
    s=p[window]
    vals=s.quantile([.05,.25,.5,.75,.95])
    prefix="PRE" if window=="n_pre" else "POST1"
    return {f"{prefix}_{key}_days":float(val) for key,val in
            zip(("min","p05","p25","median","p75","p95","max","mean"),
                (s.min(),*vals,s.max(),s.mean()))}


def baseline_summary(level,e):
    file=V49/f"V49_BLOCK200_E2_{level}_DRAWS.npz"
    with np.load(file) as f:
        ids=pd.Index(f["cluster_ids"])
        ix=f["cluster_indices"]
        official=f["estimates"]
    assert np.array_equal(ix,np.random.default_rng(SEED).integers(0,len(ids),size=ix.shape))
    d=draws(e,"value",ids,counts(ix,len(ids)))
    assert np.max(abs(d-official))<EPS
    frozen=pd.read_csv(V49/"V49_E1_E3_E2_SPATIAL_BLOCK_CI.csv").query(
        "endpoint=='E2' and analysis==@level and scale_km==200").iloc[0]
    counts1=support(e)
    x=ci(d,counts1["n_blocks"])
    assert counts1["n_events"]==frozen.n_events and counts1["n_sites"]==frozen.n_sites
    assert max(abs(e.value.mean()-frozen.estimate),abs(x["ci_low"]-frozen.ci_low),abs(x["ci_high"]-frozen.ci_high))<EPS
    return dict(analysis=level,estimate_C=e.value.mean(),frozen_estimate_C=frozen.estimate,
                max_frozen_draw_error=float(np.max(abs(d-official))),**counts1,**x)


def all_fit():
    ev=events()
    refs=reference_support(ev)
    primary=platform_stage(refs)
    pm=frozen_effect("MAIN_COMMON_MIN1")
    mn=frozen_effect("MIN3")
    assert set(map(tuple,pm[KEY].to_numpy()))==set(map(tuple,mn[KEY].to_numpy()))
    must=pm.sort_values(KEY).reset_index(drop=True)
    must3=mn.sort_values(KEY).reset_index(drop=True)
    assert np.array_equal(must[["event_id","source","control_id","n_pre","n_post"]],
                          must3[["event_id","source","control_id","n_pre","n_post"]])
    assert must.value.notna().eq((must.n_pre>=1)&(must.n_post>=1)).all()
    assert must3.value.notna().eq((must3.n_pre>=3)&(must3.n_post>=3)).all()
    error1=verify_level(primary,pm[pm.value.notna()])
    restricted=primary[primary.n_pre.ge(3)&primary.n_post.ge(3)]
    admitted=mn[mn.value.notna()].merge(ev[["event_id",BLOCK,"eid"]],on="event_id",validate="many_to_one")
    error3=verify_level(restricted,admitted)
    m0=primary
    m1=m0[m0.event_id.isin(admitted.event_id)]
    m2=m0.merge(admitted[KEY],on=KEY,validate="one_to_one")
    m3=admitted[m2.columns]
    assert m1.event_id.nunique()==m2.event_id.nunique()==m3.event_id.nunique()==_fd_config.expected("min3_e2_events")
    date_measure_error=verify_level(m2,m3)
    preref=refs.merge(m2[KEY],on=KEY,validate="many_to_one")
    assert len(preref)==int(m2.n_pre.sum()+m2.n_post.sum())
    # V49's MIN3 branch forms the same masks as Primary and only gates finite values.
    date_counts=preref.assign(phase=preref.relative_day.lt(0)).groupby(KEY+["phase"]).size().unstack(fill_value=0)
    assert np.array_equal(date_counts[True],m3.set_index(KEY).sort_index().n_pre)
    assert np.array_equal(date_counts[False],m3.set_index(KEY).sort_index().n_post)
    valid={k:v for k,v in zip(("M0","M1","M2","M3"),(m0,m1,m2,m3))}
    events_by={k:event_equal(v) for k,v in valid.items()}
    checks=[dict(check="PRIMARY_MIN3_FIXED_RANK1_ID_COUNTS",status="PASS",n=_fd_config.expected("rank_one_references")),
            dict(check="MIN3_DATE_PLATFORM_EVENT_NESTING",status="PASS",n=len(preref)),
            dict(check="INDEPENDENT_PRIMARY_EP_RECONSTRUCTION",status="PASS",max_error=error1),
            dict(check="INDEPENDENT_MIN3_EP_RECONSTRUCTION",status="PASS",max_error=error3),
            dict(check="M2_M3_SAME_DATES_AND_COMPONENTS",status="PASS",max_error=date_measure_error)]
    reproduction=[baseline_summary(l,events_by[k]) for k,l in (("M0","MAIN_COMMON_MIN1"),("M3","MIN3"))]
    save("A3_PRIMARY_MIN3_BASELINE_REPRODUCTION.csv",reproduction)
    ids,w=common_draws()
    summ=[]; comps=[]; trace=[]; contrasts=[]
    values={}
    for k,v in valid.items():
        e=events_by[k]
        d=draws(e,"value",ids,w)
        values[k]=d
        totals=support(e)
        summ.append(dict(model=k,estimate_C=e.value.mean(),**totals,**distributions(v,"n_pre"),
                         **distributions(v,"n_post"),**{f+"_C":e[f].mean() for f in NAMES[:-1]},
                         draw_universe_blocks=len(ids),**ci(d,totals["n_blocks"])))
        for field in NAMES:
            x=draws(e,field,ids,w)
            comps.append(dict(analysis=k,metric=field,estimate_C=e[field].mean(),**totals,**ci(x,totals["n_blocks"])))
            trace.append(pd.DataFrame(dict(family="E2",model=k,metric=field,draw=np.arange(1,B+1),estimate=x)))
    for label,left,right in (("D_event","M1","M0"),("D_platform","M2","M1"),("D_date","M3","M2"),("D_total","M3","M0")):
        a,b=events_by[left],events_by[right]
        dv=values[left]-values[right]
        contrasts.append(dict(family="E2",contrast=label,left=left,right=right,estimate_C=a.value.mean()-b.value.mean(),
                              n_events_left=len(a),n_events_right=len(b),draw_universe_blocks=len(ids),
                              **ci(dv,min(a[BLOCK].nunique(),b[BLOCK].nunique()))))
        trace.append(pd.DataFrame(dict(family="E2",model=label,metric="value",draw=np.arange(1,B+1),estimate=dv)))
    algebra=(values["M3"]-values["M0"])-((values["M1"]-values["M0"])+(values["M2"]-values["M1"])+(values["M3"]-values["M2"]))
    assert np.max(abs(algebra))<EPS and np.max(abs(values["M3"]-values["M2"]))<EPS
    checks.append(dict(check="D_TOTAL_DECOMPOSITION_AND_M2_M3_SHARED_DRAWS",status="PASS",
                       max_error=max(float(np.max(abs(algebra))),float(np.max(abs(values["M3"]-values["M2"]))))))
    for component in ("FD_change","C0_change"):
        d=draws(events_by["M3"],component,ids,w)-draws(events_by["M0"],component,ids,w)
        comps.append(dict(analysis="M3_MINUS_M0",metric=component,estimate_C=events_by["M3"][component].mean()-events_by["M0"][component].mean(),
                          **ci(d,events_by["M3"][BLOCK].nunique())))
    e1=E1_compare(m3,ids,w,trace,contrasts,comps,checks)
    save("A3_M0_M1_M2_M3_EFFECT_SUMMARY.csv",summ)
    save("A3_FD_C0_COMPONENT_SUMMARY.csv",comps)
    save("A3_COMMON_SUPPORT_BOOTSTRAP_CONTRASTS.csv",contrasts)
    save("A3_E1_MIN3_COMMON_SAMPLE.csv",e1)
    parquet("A3_COMMON_SUPPORT_BOOTSTRAP_DRAWS.parquet",pd.concat(trace,ignore_index=True))
    parquet("A3_E2_EVENT_PLATFORM_COMMON_SUPPORT.parquet",pd.concat(
        [v.assign(model=k) for k,v in valid.items()],ignore_index=True))
    parquet("A3_E2_PRIMARY_COMMON_DATE_KEYS.parquet",refs.assign(MIN3_EP=refs.set_index(KEY).index.isin(m3.set_index(KEY).index)))
    save("A3_ACCEPTANCE_QC.csv",checks)
    print("A3.0 and common-support gate PASS",flush=True)


def E1_compare(m3,ids,w,trace,contrasts,comps,checks):
    p=pd.read_parquet(A2/"A2_EVENT_PLATFORM_RESTRICTED_PRE.parquet",filters=[("endpoint","=","E1")])
    p=p[["event_id","site_id",BLOCK,"source","pre_days","post_days","FD_day_PRE","FD_day_POST1","M0"]].rename(
        columns={"pre_days":"n_pre","post_days":"n_post","FD_day_PRE":"FD_PRE","FD_day_POST1":"FD_POST1","M0":"value"})
    Bsub=p[p.event_id.isin(m3.event_id)]
    Csub=p.merge(m3[KEY],on=KEY,validate="one_to_one")
    metrics={"E1-A":p,"E1-B":Bsub,"E1-C":Csub,"E2-MIN3-FD-COMMON_DATES":m3.assign(value=m3.FD_change)}
    e={name:event_equal(q) for name,q in metrics.items()}
    d={name:draws(q,"value",ids,w) for name,q in e.items()}
    with np.load(V49/"V49_BLOCK200_E1_E3_COMMON_DRAWS.npz") as raw:
        assert np.max(abs(d["E1-A"]-raw["estimates"][:,0]))<EPS
    table=[]
    for name,q in e.items():
        totals=support(q)
        table.append(dict(analysis=name,date_definition="E2_FD_C0_COMMON" if name.startswith("E2") else "E1_ALL_VALID_FD_DAY",
                          estimate_C=q.value.mean(),FD_PRE_C=q.FD_PRE.mean(),FD_POST1_C=q.FD_POST1.mean(),
                          shared_with_MIN3_events=q.event_id.isin(m3.event_id).sum(),
                          **totals,**distributions(metrics[name],"n_pre"),**distributions(metrics[name],"n_post"),
                          **ci(d[name],totals["n_blocks"])))
        trace.append(pd.DataFrame(dict(family="E1",model=name,metric="value",draw=np.arange(1,B+1),estimate=d[name])))
    for left,right in (("E1-B","E1-A"),("E1-C","E1-B"),("E1-C","E1-A"),("E2-MIN3-FD-COMMON_DATES","E1-C")):
        diff=d[left]-d[right]
        contrasts.append(dict(family="E1_FD_DIAGNOSTIC",contrast=left+"__MINUS__"+right,left=left,right=right,
                              estimate_C=e[left].value.mean()-e[right].value.mean(),n_events_left=len(e[left]),
                              n_events_right=len(e[right]),draw_universe_blocks=len(ids),
                              **ci(diff,min(e[left][BLOCK].nunique(),e[right][BLOCK].nunique()))))
    checks.append(dict(check="E1_ACTUAL_MIN3_EVENT_PLATFORM_INTERSECTION",status="PASS",n=len(Csub),
                       detail=f"event intersection={Bsub.event_id.nunique()}; EP intersection={len(Csub)}; MIN3 EP={len(m3)}"))
    return table


if __name__=="__main__":
    all_fit()

