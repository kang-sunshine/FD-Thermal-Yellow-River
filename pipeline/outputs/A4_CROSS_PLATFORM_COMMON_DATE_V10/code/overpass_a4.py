"""Read observed local solar hour from the frozen candidate support for actual dates."""
import json
import numpy as np
import pandas as pd

from core_a4 import (OUT,PHASE,LOCK,BLOCK,WINDOWS,PLATFORMS,PERIODS,read,save,parquet,resampling,draws,ci,sha)

STREAMS=[(s,p) for s in PLATFORMS for p in PERIODS]


def lookup(d,src,period):
    dates=d[f"{period}_source_date_"+src]
    year=dates.dt.year
    result=np.full((len(d),3),np.nan,dtype=np.float32)
    ledger=[]
    for y,ix in year.groupby(year).groups.items():
        y=int(y)
        p=PHASE/f"source_index/{y}/{src}_{period}.npz"
        if not p.exists():
            ledger.append(dict(source=src,period=period,source_year=y,rows=len(ix),found=0,
                               path=str(p),status="NO_FROZEN_TIME_SOURCE"))
            continue
        with np.load(p,allow_pickle=False) as f:
            clock=pd.DatetimeIndex(f["dates"])
            day=clock.get_indexer(dates.loc[ix])
            site=d.loc[ix,"grid_row"].to_numpy()
            got=(day>=0)&(site>=0)
            kk=np.asarray(ix,dtype=int)[got]
            a,b=day[got],site[got]
            if len(kk):
                assert f["eligible"][a,b].all()
                for col,member in enumerate(["hour","candidate","fraction"]):
                    if member in f.files:
                        result[kk,col]=f[member][a,b]
        ledger.append(dict(source=src,period=period,source_year=y,rows=len(ix),
                           found=int(np.isfinite(result[np.asarray(ix,dtype=int),0]).sum()),
                           status="MATCHED_SOURCE_DATE_SITE" if got.all() else "PARTIAL_SOURCE_DATE_SITE",path=str(p)))
    assert not ((result[:,0]<0)|(result[:,0]>24)).any()
    return result,ledger


def summary(group,k,meta):
    raw=group[k]
    obs=group.dropna(subset=[k])
    d=obs[k]
    qs=d.quantile([.05,.25,.5,.75,.95])
    return dict(**meta,statistic="EVENT_DATE_DISTRIBUTION",variable=k,n_date_refs=len(group),
                n_finite=len(obs),missing_rate=1-d.count()/len(group),n_events=obs.event_id.nunique(),
                n_sites=obs.site_id.nunique(),n_blocks=obs[BLOCK].nunique(),
                event_equal_mean=obs.groupby("event_id")[k].mean().mean(),
                pooled_mean=d.mean(),p05=qs[.05],p25=qs[.25],median=qs[.5],p75=qs[.75],p95=qs[.95],
                iqr=qs[.75]-qs[.25])


def time_metrics(d,attrs):
    clocks=[s+"_"+p+"_clock_hour" for s,p in STREAMS]+["G_day_clock_hour","G_night_clock_hour"]
    local=[s+"_"+p+"_local_solar_hour" for s,p in STREAMS]
    output=[]
    for window,group in d.groupby("window"):
        for col in clocks+local:
            output.append(summary(group,col,dict(scope="ALL",stratum="ALL",window=window)))
        for field in ("year","physical_year","calendar_season",BLOCK):
            for k,part in group.groupby(field):
                for col in clocks+local:
                    output.append(summary(part,col,dict(scope=field,stratum=k,window=window)))
    ids,w=resampling()
    mean=d.groupby(["event_id","window"])[clocks].mean().unstack()
    low=d.groupby(["event_id","window"])[clocks].count().unstack()
    event=attrs.set_index("event_id")[["site_id",BLOCK,"year","tSM_month","lag_group"]].copy()
    for k in clocks:
        for win in WINDOWS:
            event[k+"_"+win]=mean[(k,win)].reindex(event.index)
            event["n_"+k+"_"+win]=low[(k,win)].reindex(event.index)
        event[k+"_drift"]=event[k+"_POST1"]-event[k+"_PRE"]
        q=event.reset_index().rename(columns={k+"_drift":"value"}).dropna(subset=["value"])
        v=draws(q,"value",ids,w)
        r=dict(scope="ALL",stratum="ALL",window="POST1_MINUS_PRE",statistic="PAIRED_IN_EVENT_CLOCK_CHANGE",
               variable=k,n_events=len(q),n_sites=q.site_id.nunique(),n_blocks=q[BLOCK].nunique(),
               event_equal_mean=q.value.mean(),p05=q.value.quantile(.05),p25=q.value.quantile(.25),
               median=q.value.median(),p75=q.value.quantile(.75),p95=q.value.quantile(.95),
               iqr=q.value.quantile(.75)-q.value.quantile(.25),**ci(v,q[BLOCK].nunique()))
        output.append(r)
        if k.startswith("G_"):
            for wi in WINDOWS:
                q=event.reset_index().rename(columns={k+"_"+wi:"value"}).dropna(subset=["value"])
                v=draws(q,"value",ids,w)
                output.append(dict(scope="ALL",stratum="ALL",window=wi,variable=k,
                                   statistic="PAIRED_AQUA_MINUS_TERRA_TIME_SAME_PHYSICAL_DATE",
                                   n_events=len(q),n_sites=q.site_id.nunique(),n_blocks=q[BLOCK].nunique(),
                                   event_equal_mean=q.value.mean(),**ci(v,q[BLOCK].nunique())))
    return output,event.reset_index()


def main():
    own=read("A4_P0_ORIGINAL_EVENT_COMPONENTS.parquet")
    m=read("A4_COMMON_EVENT_MEMBERSHIP.parquet")
    d=read("A4_P0_PAIRED_DATE_UNION.parquet")
    d=d.merge(own[["event_id","year",BLOCK]],on="event_id",validate="many_to_one")
    g=pd.Index(pd.read_csv(PHASE/"analysis_grid.csv",usecols=["site_id"]).site_id)
    d["grid_row"]=g.get_indexer(d.site_id)
    assert d.grid_row.ge(0).all()
    month=d.physical_date.dt.month
    d["physical_year"]=d.physical_date.dt.year
    d["calendar_season"]=np.select([month.isin([12,1,2]),month.between(3,5),month.between(6,8)],
                                    ["DJF","MAM","JJA"],default="SON")
    sources=[]
    for src,period in STREAMS:
        r,l=lookup(d,src,period)
        sources.extend(l)
        key=f"{src}_{period}"
        d[key+"_local_solar_hour"]=r[:,0]
        hour=r[:,0].astype(float)
        d[key+"_clock_hour"]=np.where((hour<12)&(period=="night"),hour+24,hour)
        d[key+"_raw_LST_C"]=r[:,1]
        d[key+"_candidate_area_fraction"]=r[:,2]
        d[key+"_implied_clim_C"]=r[:,1].astype(float)-d[f"{period}_anomaly_C_{src}"]
    for p in PERIODS:
        d[f"G_{p}_clock_hour"]=d["AQUA_"+p+"_clock_hour"]-d["TERRA_"+p+"_clock_hour"]
    all_dates=d
    e=own[own.event_id.isin(m.loc[m.MIN1,"event_id"])]
    d=all_dates[all_dates.common_four_streams&all_dates.event_id.isin(e.event_id)].copy()
    assert d.groupby("event_id").window.nunique().eq(2).all()
    results,evt=time_metrics(d,e)
    layer=[("P0",all_dates),("P1",all_dates[all_dates.event_id.isin(e.event_id)]),("P2",d)]
    layer.extend((f"P3_MIN{k}",d[d.event_id.isin(m.loc[m[f"MIN{k}"],"event_id"])]) for k in (2,3))
    for study,data in layer:
        for window,g in data.groupby("window"):
            for src,p in STREAMS:
                part=g[g[f"{p}_source_date_{src}"].notna()]
                for metric in ("clock_hour","local_solar_hour"):
                    results.append(summary(part,f"{src}_{p}_{metric}",
                                           dict(scope="STUDY_LAYER",stratum=study,window=window)))
    # Stability support and clock thresholds are finalized without calculating new thermal effects.
    derived=json.loads(LOCK.read_text())["overpass"]
    for s,p in STREAMS:
        key=f"{s}_{p}_clock_hour"
        event_counts=d.groupby(["event_id","window"])[key].size().unstack().reindex(evt.event_id)
        for win in WINDOWS:
            eq=evt["n_"+key+"_"+win].to_numpy()==event_counts[win].to_numpy()
            evt[f"{key}_complete_"+win]=eq
    evt["all_four_clocks_complete"]=evt.filter(regex="_complete_(PRE|POST1)$").all(axis=1)
    evt["max_abs_stream_clock_drift_h"]=evt[[f"{s}_{p}_clock_hour_drift" for s,p in STREAMS]].abs().max(axis=1)
    support={}
    for limit in derived["prespecified_drift_h"]:
        column=f"stable_{limit:g}h"
        evt[column]=evt.all_four_clocks_complete & evt.max_abs_stream_clock_drift_h.le(limit)
        z=evt[evt[column]]
        support[column]=dict(n_events=len(z),n_sites=z.site_id.nunique(),n_blocks=z[BLOCK].nunique())
    drift=evt.loc[evt.all_four_clocks_complete,"max_abs_stream_clock_drift_h"]
    record=dict(design_sha256=sha(LOCK),n_P2_events=len(evt),n_complete=len(drift),
                source_date_roles_preserved=True,max_drift_median=float(drift.median()) if len(drift) else None,
                max_drift_p95=float(drift.quantile(.95)) if len(drift) else None,support=support)
    (OUT/"A4_OVERPASS_PRE_EFFECT_SUPPORT_LOCK.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    parquet("A4_P2_COMMON_DATE_FOUR_STREAM_DETAILS.parquet",d.drop(columns="grid_row"))
    parquet("A4_P2_EVENT_CLOCK_DRIFT.parquet",evt)
    parquet("A4_P0_EVENT_DATE_TIME_LINKS.parquet",all_dates[["event_id","site_id","physical_date","window"]+
            [f"{s}_{p}_local_solar_hour" for s,p in STREAMS]])
    save("A4_ACTUAL_OVERPASS_TIME_SUMMARY.csv",results)
    save("A4_OVERPASS_INPUT_REFERENCES.csv",sources)
    print("Observed time support locked before new P2 effects:",record,flush=True)


if __name__=="__main__":
    main()

