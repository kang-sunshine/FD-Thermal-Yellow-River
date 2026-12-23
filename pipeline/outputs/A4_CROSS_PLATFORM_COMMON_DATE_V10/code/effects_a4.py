"""Event-paired A4 contrasts on exactly the selected original or four-stream dates."""
import json
import numpy as np
import pandas as pd

from core_a4 import (OUT,LOCK,B,BLOCK,EPS,WINDOWS,PLATFORMS,PERIODS,STUDIES,read,save,parquet,
                     metric_table,resampling,draws,ci,sha)


def dist(x):
    q=x.quantile([.05,.25,.5,.75,.95])
    return dict(n=len(x),n_zero=int(x.eq(0).sum()),total=x.sum(),mean=x.mean(),p05=q[.05],p25=q[.25],
                median=q[.5],p75=q[.75],p95=q[.95],min=x.min(),max=x.max())


def dsummary(detail):
    out=[]
    metrics=["Terra_dates","Aqua_dates","common_dates","union_dates","Jaccard","Terra_only_dates","Aqua_only_dates",
             "equal_window_sets","both_windows_equal","MIN1","MIN2","MIN3"]
    for window,group in detail.groupby("window"):
        for k in metrics:
            out.append(dict(window=window,metric=k,n_events=len(group),n_sites=group.site_id.nunique(),
                            n_blocks=group[BLOCK].nunique(),**dist(group[k].astype(float))))
    return out


def add_support(sub,date_info):
    ids=sub.event_id
    d=date_info[date_info.event_id.isin(ids)]
    record=dict(n_events=len(sub),n_sites=sub.site_id.nunique(),n_blocks=sub[BLOCK].nunique())
    for win in WINDOWS:
        q=d[d.window.eq(win)]
        vals={field:int(q[field].sum()) for field in ["Terra_dates","Aqua_dates","common_dates","union_dates"]}
        record.update({win+"_"+k:v for k,v in vals.items()})
    return record


def raw_climatology(d):
    d=d.copy()
    all_keys=[f"{s}_{p}_raw_LST_C" for s in PLATFORMS for p in PERIODS]
    bad=set(d.loc[d[all_keys].isna().any(axis=1),"event_id"])
    d=d[~d.event_id.isin(bad)]
    rows=[]
    for w,t in d.groupby("window"):
        for p in PERIODS:
            for src in PLATFORMS:
                for stype in ("raw_LST_C","implied_clim_C"):
                    col=f"{src}_{p}_{stype}"
                    u=t.groupby("event_id")[col].mean()
                    rows.append(dict(window=w,period=p,stream=src,component=stype,n_dates=len(t),
                                     n_events=len(u),estimate_C=u.mean()))
            raw=t[f"AQUA_{p}_raw_LST_C"].astype(float)-t[f"TERRA_{p}_raw_LST_C"]
            clim=t[f"AQUA_{p}_implied_clim_C"]-t[f"TERRA_{p}_implied_clim_C"]
            an=t[f"{p}_anomaly_C_AQUA"]-t[f"{p}_anomaly_C_TERRA"]
            assert np.max(np.abs((raw-clim)-an))<1e-8
            for col,kind in ((raw,"raw_LST_C"),(clim,"implied_clim_C"),(an,"seasonal_anomaly_C")):
                u=col.groupby(t.event_id).mean()
                rows.append(dict(window=w,period=p,stream="AQUA_MINUS_TERRA",component=kind,n_dates=len(t),
                                 n_events=len(u),estimate_C=u.mean()))
    save("A4_P2_RAW_LST_AND_IMPLIED_CLIMATOLOGY.csv",rows)


def timing_sensitivity(p2,clocks,clock_lock,ids,weights,ledger):
    frame=p2.merge(clocks,on=["event_id","site_id","year",BLOCK,"lag_group","tSM_month"],validate="one_to_one",
                   suffixes=("","_clock"))
    assert len(frame)==len(p2)
    out=[]
    base=draws(p2,"G_E3",ids,weights)
    for threshold in json.loads(LOCK.read_text())["overpass"]["prespecified_drift_h"]:
        field=f"stable_{threshold:g}h"
        q=frame[frame[field]]
        conf=clock_lock["support"][field]
        assert len(q)==conf["n_events"] and q[BLOCK].nunique()==conf["n_blocks"]
        nblocks=q[BLOCK].nunique()
        for key in ["G_E3","TERRA_E3","AQUA_E3"]:
            val=draws(q,key,ids,weights)
            c=ci(val,nblocks)
            out.append(dict(statistic="EFFECT_FIXED_P2_DATES",threshold_h=threshold,metric=key,
                            status="SUPPORTED" if nblocks>=10 else "NOT_INFORMATIVE",
                            n_events=len(q),n_sites=q.site_id.nunique(),n_blocks=nblocks,
                            event_retention=len(q)/len(p2),estimate=q[key].mean(),**c))
            ledger.append(pd.DataFrame(dict(analysis=field,metric=key,draw=np.arange(1,B+1),value=val)))
            if key=="G_E3":
                b=val-base
                out.append(dict(statistic="STABLE_SUBSET_MINUS_FULL_P2",threshold_h=threshold,metric=key,
                                status="SUPPORTED" if nblocks>=10 else "NOT_INFORMATIVE",n_events=len(q),
                                n_sites=q.site_id.nunique(),n_blocks=nblocks,event_retention=len(q)/len(p2),
                                estimate=q.G_E3.mean()-p2.G_E3.mean(),**ci(b,nblocks)))
    for k in [f"{s}_{p}_clock_hour_drift" for s in PLATFORMS for p in PERIODS]+[
            f"G_{p}_clock_hour_{w}" for p in PERIODS for w in ["PRE","POST1","drift"]]:
        t=frame.dropna(subset=[k,"G_E3"])
        ss=t[k].rank().corr(t.G_E3.rank())
        out.append(dict(statistic="DESCRIPTIVE_SPEARMAN_WITH_G_E3",metric=k,n_events=len(t),n_sites=t.site_id.nunique(),
                        n_blocks=t[BLOCK].nunique(),estimate=ss,
                        status="UNADJUSTED_DESCRIPTIVE_ASSOCIATION"))
    save("A4_OVERPASS_TIME_SENSITIVITY.csv",out)


def main():
    lock=json.loads((OUT/"A4_OVERPASS_PRE_EFFECT_SUPPORT_LOCK.json").read_text())
    assert lock["design_sha256"]==sha(LOCK)
    p0=read("A4_P0_ORIGINAL_EVENT_COMPONENTS.parquet")
    daily=read("A4_P0_PAIRED_DATE_UNION.parquet")
    member=read("A4_COMMON_EVENT_MEMBERSHIP.parquet")
    dates=read("A4_EVENT_DATE_SUPPORT.parquet")
    clock=read("A4_P2_EVENT_CLOCK_DRIFT.parquet")
    p1=p0[p0.event_id.isin(member.loc[member.MIN1,"event_id"])]
    p2=metric_table(daily,p1,True)
    ids,weight=resampling()
    assert len(p1)==len(p2)==lock["n_P2_events"] and p1.event_id.equals(p2.event_id)
    assert p2.G_E3.notna().all()
    studies=dict(P0=p0,P1=p1,P2=p2)
    restricted_p2={}
    ledger=[]
    max_p3=0.
    for n in (2,3):
        retained=p2[p2.event_id.isin(member.loc[member[f"MIN{n}"],"event_id"])]
        # Independently assemble the strict cohort from raw intersection dates and reaggregate.
        w=daily[daily.common_four_streams].groupby(["event_id","window"]).size().unstack(fill_value=0)
        actual=w.index[w.PRE.ge(n)&w.POST1.ge(n)]
        match=p0[p0.event_id.isin(actual)]
        hist=metric_table(daily[daily.event_id.isin(actual)],match,True)
        assert hist.event_id.equals(retained.event_id)
        cs=[k for k in hist if k.startswith(("AQUA_","TERRA_","G_"))]
        error=np.max(np.abs(hist[cs].to_numpy()-retained[cs].to_numpy()))
        assert error<EPS
        max_p3=max(max_p3,error)
        restricted_p2[n]=retained
        studies[f"P3_MIN{n}"]=hist
    rows=[];components=[];means={};draws_all={}
    for symbol,selection in studies.items():
        metrics=[c for c in selection if c.startswith(("TERRA_","AQUA_","G_"))]
        info=add_support(selection,dates)
        match=symbol in ("P2","P3_MIN2","P3_MIN3")
        row=dict(study=symbol,**info,event_retention_vs_P0=len(selection)/len(p0),
                 grid_retention_vs_P0=selection.site_id.nunique()/p0.site_id.nunique(),
                 date_mode="FOUR_STREAM_COMMON" if match else "ORIGINAL_PLATFORM_SUPPORT")
        for win in WINDOWS:
            for p in ["Terra","Aqua"]:
                row[win+"_"+p+"_dates_used"]=row[win+("_common_dates" if match else f"_{p}_dates")]
        for f in metrics:
            ds=draws(selection,f,ids,weight)
            e=selection[f].mean()
            u=ci(ds,info["n_blocks"])
            components.append(dict(study=symbol,metric=f,estimate_C=e,**info,**u))
            ledger.append(pd.DataFrame(dict(analysis=symbol,metric=f,draw=np.arange(1,B+1),value=ds)))
            if f.endswith("_E3"):
                row.update({f+"_C":e,f+"_ci_low":u["ci_low"],f+"_ci_high":u["ci_high"]})
                if f=="G_E3":
                    means[symbol]=e
                    draws_all[symbol]=ds
        row.update(ci_convention="NOMINAL95_SHARED_S1_41_BLOCK_WEIGHTS",seed=20261024,
                   bootstrap_finite=int(np.isfinite(draws_all[symbol]).sum()))
        rows.append(row)
    contrast=[]
    terms=[("D_event","P1","P0"),("D_date","P2","P1"),("D_total","P2","P0"),
           ("P3_MIN2_MINUS_P2","P3_MIN2","P2"),("P3_MIN3_MINUS_P2","P3_MIN3","P2")]
    for label,left,right in terms:
        val=draws_all[left]-draws_all[right]
        block=min(studies[left][BLOCK].nunique(),studies[right][BLOCK].nunique())
        contrast.append(dict(contrast=label,left=left,right=right,estimate_C=means[left]-means[right],
                             left_estimate_C=means[left],right_estimate_C=means[right],
                             n_events_left=len(studies[left]),n_events_right=len(studies[right]),
                             **ci(val,block)))
        ledger.append(pd.DataFrame(dict(analysis=label,metric="G_E3",draw=np.arange(1,B+1),value=val)))
    for n,ref in restricted_p2.items():
        label=f"P3_MIN{n}"
        ref_draws=draws(ref,"G_E3",ids,weight)
        v=draws_all[label]-ref_draws
        assert np.max(abs(v))<EPS
        contrast.append(dict(contrast=f"{label}_MINUS_P2_ON_IDENTICAL_SUBSET",left=label,
                             right=f"P2_RESTRICTED_TO_MIN{n}",estimate_C=means[label]-ref.G_E3.mean(),
                             left_estimate_C=means[label],right_estimate_C=ref.G_E3.mean(),
                             n_events_left=len(ref),n_events_right=len(ref),**ci(v,ref[BLOCK].nunique())))
    res=draws_all["P2"]-draws_all["P0"]-((draws_all["P1"]-draws_all["P0"])+(draws_all["P2"]-draws_all["P1"]))
    decomp=np.max(np.abs(res))
    assert decomp<EPS
    timing_sensitivity(p2,clock,lock,ids,weight,ledger)
    raw_climatology(read("A4_P2_COMMON_DATE_FOUR_STREAM_DETAILS.parquet"))
    save("A4_COMMON_DATE_SUPPORT_SUMMARY.csv",dsummary(dates))
    save("A4_P0_P1_P2_P3_EFFECT_SUMMARY.csv",rows)
    save("A4_PLATFORM_BOOTSTRAP_CONTRASTS.csv",contrast)
    save("A4_DAY_NIGHT_COMPONENT_SUMMARY.csv",components)
    parquet("A4_MODEL_EVENT_LEVEL_EFFECTS.parquet",pd.concat(
        [f.assign(study=k) for k,f in studies.items()],ignore_index=True))
    parquet("A4_BOOTSTRAP_DRAWS.parquet",pd.concat(ledger,ignore_index=True))
    checks=[dict(check="P1_P2_EXACT_EVENT_MATCH",status="PASS",n=len(p2)),
            dict(check="P3_SAME_AS_P2_ON_IDENTICAL_RETAINED_EVENTS",status="PASS",detail=max_p3),
            dict(check="EVENT_PAIRED_PLATFORM_AND_WINDOW_COMPONENT_CLOSURE",status="PASS",n=len(components)),
            dict(check="SHARED_BOOTSTRAP_EVENT_DATE_DECOMPOSITION",status="PASS",detail=decomp),
            dict(check="OBSERVED_FOUR_CLOCK_STREAM_SUPPORT",status="PASS" if lock["n_complete"]==len(p2) else "PARTIAL",
                 n=lock["n_complete"],detail=sha(OUT/"A4_OVERPASS_PRE_EFFECT_SUPPORT_LOCK.json"))]
    old=read("A4_ACCEPTANCE_QC.csv")
    save("A4_ACCEPTANCE_QC.csv",pd.concat([old[~old.check.isin([x["check"] for x in checks])],pd.DataFrame(checks)],ignore_index=True))
    print(pd.DataFrame(rows)[["study","n_events","TERRA_E3_C","AQUA_E3_C","G_E3_C","G_E3_ci_low","G_E3_ci_high"]].to_string(index=False))


if __name__=="__main__":
    main()

