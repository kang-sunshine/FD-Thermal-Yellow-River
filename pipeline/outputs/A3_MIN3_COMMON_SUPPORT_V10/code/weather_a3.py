"""Compare within-event weather on supported and unsupported frozen relative dates."""
import numpy as np
import pandas as pd

from core_a3 import OUT,PHASE,PLATFORMS,BLOCK,common_draws,draws,ci,save,parquet
from day_inputs_a3 import C0,FD,FIELDS,REASON_LABELS

ROLES=("FD","C0")
WINDOWS={"PRE":slice(0,25),"POST1":slice(25,32)}
STATES=("NEITHER","FD_ONLY","C0_ONLY","BOTH")


def load_inputs():
    ev=pd.read_parquet(OUT/"A3_RANK1_CALENDAR_EVENT_KEYS.parquet")
    with np.load(OUT/"A3_RANK1_CALENDAR_SUPPORT_MASKS.npz") as z:
        dates,reason,primary=z["dates"],z["reason"],z["primary"]
    sites=pd.Index(pd.read_csv(PHASE/"analysis_grid.csv",usecols=["site_id"]).site_id)
    site=sites.get_indexer(ev.site_id)
    assert (site>=0).all()
    key=dates.astype(np.int64)*len(sites)+site[None,:,None]
    lookup=pd.read_parquet(OUT/"A3_RANK1_CALENDAR_ERA_LOOKUP.parquet").set_index("site_day_key")
    assert lookup.index.is_unique
    ix=lookup.index.get_indexer(key.ravel())
    assert (ix>=0).all()
    wx=lookup[list(FIELDS)].to_numpy()[ix].reshape(*dates.shape,len(FIELDS))
    return ev,reason,primary,wx


def selected(met,group):
    good=group&np.isfinite(met)
    n=good.sum(axis=-1)
    s=np.where(good,met,0).sum(axis=-1,dtype=float)
    return np.divide(s,n,out=np.full(n.shape,np.nan),where=n>0),n


def common_stats(ev,closed,met,selectors,stage,role,source,definition,var,ids,w,trace):
    q1,q0=np.array(selectors)
    present=np.isfinite(met)
    mean1,n1=selected(met,q1)
    mean0,n0=selected(met,q0)
    keep=(n1>0)&(n0>0)
    a,b=np.where(keep)
    pairs=ev.iloc[b][["event_id","site_id",BLOCK]].assign(value=(mean1-mean0)[a,b])
    e=pairs.groupby(["event_id","site_id",BLOCK],as_index=False).value.mean()
    n_blocks=e[BLOCK].nunique()
    ds=draws(e,"value",ids,w)
    record=dict(cohort=closed,phase=stage,role=role,source=source,support_definition=definition,
                variable=var,statistic="PAIRED_WITHIN_EVENT_PLATFORM",estimate_O1_minus_O0=e.value.mean(),
                n_O1_calendar=int(q1.sum()),n_O0_calendar=int(q0.sum()),n_O1_matched=int(n1.sum()),
                n_O0_matched=int(n0.sum()),
                O1_weather_missing_rate=1-present[q1].mean() if q1.any() else np.nan,
                O0_weather_missing_rate=1-present[q0].mean() if q0.any() else np.nan,
                n_O1_matched_on_paired_EP=int(n1[keep].sum()),n_O0_matched_on_paired_EP=int(n0[keep].sum()),
                n_paired_event_platforms=len(pairs),n_events=len(e),n_sites=e.site_id.nunique(),n_blocks=n_blocks,
                **ci(ds,n_blocks))
    trace.append(pd.DataFrame(dict(cohort=closed,phase=stage,role=role,source=source,support_definition=definition,
                                   variable=var,draw=np.arange(1,len(ds)+1),estimate_O1_minus_O0=ds)))
    return record


def pool(met,mask,identity,category):
    x=met[mask]
    good=x[np.isfinite(x)]
    return dict(**identity,statistic="POOLED_CALENDAR_DATE_REFERENCES",category=category,
                n_calendar=len(x),n_weather_matched=len(good),weather_missing_rate=1-len(good)/len(x) if len(x) else np.nan,
                mean=float(np.mean(good,dtype=float)) if len(good) else np.nan)


def descriptors(ee,reason,primary,wx):
    sid,weight=common_draws()
    paired=[];pooled=[];daily_reasons=[];trace=[]
    obs=reason==0
    both=obs[:,FD]&obs[:,C0]
    states=obs[:,FD].astype(np.uint8)+2*obs[:,C0].astype(np.uint8)
    scope=np.ones(primary.shape,bool)
    for tag,cohort in [("PRIMARY_EP",primary),("ALL_FROZEN_RANK1_PLATFORM_CALENDAR",scope)]:
        for stage,times in WINDOWS.items():
            for src,sl in [("ALL",slice(None)),("TERRA",slice(0,1)),("AQUA",slice(1,2))]:
                scope2=cohort[sl,:,None]
                for limb,role in enumerate(ROLES):
                    local=obs[sl,limb,:,times]
                    joint=both[sl,:,times]
                    which=states[sl,:,times]
                    masklocal=(scope2&local,scope2&~local)
                    maskjoint=(scope2&joint,scope2&~joint)
                    masc=np.broadcast_to(scope2,local.shape)
                    rr=reason[sl,limb,:,times]
                    codes=rr[masc]
                    weather_counts=np.bincount(codes,minlength=len(REASON_LABELS))
                    for code,label in enumerate(REASON_LABELS):
                        daily_reasons.append(dict(cohort=tag,phase=stage,role=role,source=src,
                                                  partition="OWN_ARM_REASON",category=label,n_calendar=int(weather_counts[code]),
                                                  n_calendar_total=int(masc.sum()),fraction=weather_counts[code]/masc.sum()))
                    if role=="FD":
                        for k,label in enumerate(STATES):
                            n=int((masc&(which==k)).sum())
                            daily_reasons.append(dict(cohort=tag,phase=stage,role="PAIRED_FD_C0",source=src,
                                                      partition="JOINT_FOUR_STATES",category=label,n_calendar=n,
                                                      n_calendar_total=int(masc.sum()),fraction=n/masc.sum()))
                    for j,var in enumerate(FIELDS):
                        met=np.broadcast_to(wx[limb,:,times,j],local.shape)
                        identity=dict(cohort=tag,phase=stage,role=role,source=src,variable=var)
                        for name,selector in [("OWN_ARM_O1_VS_O0",masklocal),("BOTH_VALID_VS_OTHER",maskjoint)]:
                            paired.append(common_stats(ee,tag,met,selector,stage,role,src,name,var,sid,weight,trace))
                        for cat,selector in zip(("O1","O0"),masklocal):
                            pooled.append(pool(met,selector,dict(**identity,support_definition="OWN_ARM_O1_VS_O0"),cat))
                        for code,cat in enumerate(STATES):
                            pooled.append(pool(met,masc&(which==code),dict(**identity,support_definition="JOINT_FOUR_STATES"),cat))
    return pd.DataFrame(paired+pooled),pd.DataFrame(daily_reasons),pd.concat(trace,ignore_index=True)


def main():
    ev,reason,primary,wx=load_inputs()
    assert reason.shape==(2,2,len(ev),32) and wx.shape==(2,len(ev),32,len(FIELDS))
    result,reasons,trace=descriptors(ev,reason,primary,wx)
    save("A3_OBSERVED_UNOBSERVED_WEATHER.csv",result)
    save("A3_CALENDAR_OBSERVATION_SUPPORT_REASON_COUNTS.csv",reasons)
    parquet("A3_WEATHER_BLOCK_BOOTSTRAP_DRAWS.parquet",trace)
    print("Weather comparison rows",len(result),flush=True)


if __name__=="__main__":
    main()

