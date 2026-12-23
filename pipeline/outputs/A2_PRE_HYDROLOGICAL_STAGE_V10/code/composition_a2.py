"""Stage composition and descriptive RZSM distributions with explicit denominators."""
import numpy as np
import pandas as pd

from core_a2 import OUT,PLATFORMS,save
from reconstruct_a2 import COMPONENTS


def stage_classes(frame, cols):
    n=frame[cols].to_numpy()
    pattern=(n>0).astype(np.int8)@np.array([1,2,4])
    return dict(only_P0=int((pattern==1).sum()),only_P1=int((pattern==2).sum()),only_P2=int((pattern==4).sum()),
                mixed_stages=int((~np.isin(pattern,[0,1,2,4])).sum()),
                any_P2=int((n[:,2]>0).sum()),all_P2=int((pattern==4).sum()),
                fraction_any_P2=float((n[:,2]>0).mean()),fraction_all_P2=float((pattern==4).mean()))


def calendar_table(e,ep):
    tasks=[("FORMAL_EVENTS","ALL",e)]
    for end,d in ep.groupby("endpoint"):
        for src in ("ALL",*PLATFORMS):
            q=d if src=="ALL" else d[d.source.eq(src)]
            el=e[e.eid.isin(q.eid)]
            tasks.append((end,src,el))
    out=[]
    for end,src,d in tasks:
        classes=stage_classes(d,["calendar_P0","calendar_P1","calendar_P2"])
        sub=ep[ep.endpoint.eq(end)]
        if src!="ALL":sub=sub[sub.source.eq(src)]
        for k in range(3):
            x=d[f"calendar_P{k}"]
            out.append(dict(endpoint=end,source=src,stage=f"P{k}",n_events=len(d),n_sites=d.site_id.nunique(),
                            n_event_platforms=len(sub) if end!="FORMAL_EVENTS" else np.nan,
                            n_calendar_event_days=len(d)*25,n_stage_calendar_event_days=int(x.sum()),
                            pooled_calendar_fraction=x.sum()/float(len(d)*25),
                            event_equal_calendar_fraction=(x/25).mean(),**classes))
    return pd.DataFrame(out)


def observation_table(daily,ep):
    out=[]
    for endpoint,r in daily.groupby("endpoint"):
        for src in ("ALL",*PLATFORMS):
            q=r if src=="ALL" else r[r.source.eq(src)]
            e=ep[ep.endpoint.eq(endpoint)]
            if src!="ALL":
                e=e[e.source.eq(src)]
            union=q.drop_duplicates(["eid","relative_day"])
            cols=["calendar_P0","calendar_P1","calendar_P2"]
            one=e.drop_duplicates("eid")[["eid","site_id",*cols]]
            hist=union.groupby(["eid","stage"]).size().unstack(fill_value=0).reindex(index=one.eid,columns=range(3),fill_value=0)
            ep_counts=e[[f"n_P{k}" for k in range(3)]]
            assert hist.sum(axis=1).gt(0).all() and ep_counts.sum(axis=1).eq(e.pre_days).all()
            obs_class=stage_classes(hist,[0,1,2])
            ep_class=stage_classes(ep_counts,[f"n_P{k}" for k in range(3)])
            cal_class=stage_classes(one,cols)
            assert len(q)==ep_counts.to_numpy().sum() and len(union)==hist.to_numpy().sum()
            for k in range(3):
                s=q[q.stage.eq(k)]
                u=union[union.stage.eq(k)]
                n_ep_k=int(e[f"n_P{k}"].sum())
                n_cal=int(e[f"calendar_P{k}"].sum())
                n_union_cal=int(one[f"calendar_P{k}"].sum())
                fr=e.assign(frac=e[f"n_P{k}"]/e.pre_days).groupby("eid").frac.mean()
                assert n_ep_k==len(s)
                out.append(dict(endpoint=endpoint,source=src,stage=f"P{k}",n_events=e.eid.nunique(),
                                n_sites=e.site_id.nunique(),n_event_platforms=len(e),n_events_with_stage_obs=u.eid.nunique(),
                                n_PRE_event_platform_date_refs=len(q),n_PRE_stage_event_platform_date_refs=n_ep_k,
                                n_PRE_unique_event_days=len(union),n_PRE_stage_unique_event_days=len(u),
                                n_stage_unique_site_physical_day_platform=s.drop_duplicates(["site_id","FD_physical_date","source"]).shape[0],
                                n_stage_unique_physical_dates=s.FD_physical_date.nunique(),
                                n_PRE_stage_calendar_event_platform_days=n_cal,
                                n_PRE_stage_calendar_unique_event_days=n_union_cal,
                                pooled_event_platform_observed_fraction=n_ep_k/len(q),
                                event_equal_platform_equal_observed_fraction=fr.mean(),
                                event_equal_union_date_observed_fraction=hist[k].div(hist.sum(axis=1)).mean(),
                                pooled_union_date_observed_fraction=len(u)/len(union),
                                calendar_fraction_same_event_set=n_union_cal/(25*len(one)),
                                calendar_fraction_event_platform_weighted=n_cal/float(25*len(e)),
                                stage_coverage_event_platform=n_ep_k/n_cal if n_cal else np.nan,
                                stage_coverage_unique_event_days=len(u)/n_union_cal if n_union_cal else np.nan,
                                **{f"event_union_{k}":v for k,v in obs_class.items()},
                                **{f"event_platform_{k}":v for k,v in ep_class.items()},
                                **{f"calendar_event_{k}":v for k,v in cal_class.items()}))
    return pd.DataFrame(out)


def descript(g,value,hydro=False,dates=None,state=None):
    z=g.dropna(subset=[value])
    x=z[value]
    if not len(z):
        return dict(n_obs=0,n_events=0,n_sites=0,n_event_platforms=0,n_distinct_date_refs=0)
    q=x.quantile([.05,.25,.5,.75,.95])
    unit=["eid","source"] if "source" in z else ["eid"]
    ev_eq=z.groupby(unit,sort=False)[value].mean().groupby("eid").mean()
    out=dict(n_obs=len(z),n_events=z.eid.nunique(),n_sites=z.site_id.nunique(),
             n_event_platforms=z[["eid","source"]].drop_duplicates().shape[0] if "source" in z else np.nan,
             n_distinct_date_refs=z[["eid",dates]].drop_duplicates().shape[0] if dates else np.nan,
             pooled_mean=x.mean(),event_equal_mean=ev_eq.mean(),p05=q[.05],p25=q[.25],median=q[.5],
             p75=q[.75],p95=q[.95],pooled_sd=x.std(ddof=1))
    if hydro:
        independent=z.drop_duplicates(["site_id",state])[value]
        out.update(n_unique_site_pentads=len(independent),unique_site_pentad_mean=independent.mean(),
                   unique_site_pentad_p05=independent.quantile(.05),unique_site_pentad_median=independent.median(),
                   unique_site_pentad_p95=independent.quantile(.95),
                   pooled_pct_le20=x.le(20).mean(),pooled_pct_ge40=x.ge(40).mean(),
                   unique_pentad_pct_le20=independent.le(20).mean(),unique_pentad_pct_ge40=independent.ge(40).mean())
    return out


def lst_rzsm(cal,daily):
    rows=[]
    def add(g,endpoint,src,k,variable,col,role,date,state=None):
        rows.append(dict(endpoint=endpoint,source=src,stage=f"P{k}",variable=variable,role=role,
                         grouping_stage_is_FD=True,unit="percentile" if state else "degC",
                         **descript(g,col,hydro=state is not None,dates=date,state=state)))
    for k,g in cal.groupby("stage"):
        add(g,"FORMAL_EVENTS","CALENDAR",k,"RZSM_PERCENTILE","RZSM_pct","FD","physical_date","pentad_ref")
    for endpoint,d in daily.groupby("endpoint"):
        for src in ("ALL",*PLATFORMS):
            z=d if src=="ALL" else d[d.source.eq(src)]
            for k,g in z.groupby("stage"):
                for part in COMPONENTS[endpoint]:
                    role=part.split("_")[0]
                    add(g,endpoint,src,k,part+"_ANOMALY",part+"_anomaly_C",role,role+"_physical_date")
                add(g,endpoint,src,k,"RZSM_PERCENTILE","FD_RZSM_pct","FD","FD_physical_date","FD_pentad_ref")
                if endpoint=="E2":
                    add(g,endpoint,src,k,"RZSM_PERCENTILE","C0_RZSM_pct","C0_SYNC_TO_FD_STAGE",
                        "C0_physical_date","C0_pentad_ref")
    return pd.DataFrame(rows)


def main():
    ep=pd.read_parquet(OUT/"A2_EVENT_PLATFORM_RESTRICTED_PRE.parquet")
    e=pd.read_parquet(OUT/"A2_EVENT_CALENDAR_STAGE_COUNTS.parquet")
    daily=pd.read_parquet(OUT/"A2_EVENT_PLATFORM_OBSERVED_DATES.parquet",filters=[("relative_day","<",0)])
    daily=daily.merge(e[["eid","site_id"]],on="eid",validate="many_to_one")
    cal=pd.read_parquet(OUT/"A2_PRE_CALENDAR_RZSM_DAY_LINKS.parquet").merge(
        e[["eid","site_id"]],on="eid",validate="many_to_one")
    assert len(cal)==25*len(e) and cal.RZSM_pct.notna().all() and daily.FD_RZSM_pct.notna().all()
    assert daily[daily.endpoint.eq("E2")].C0_RZSM_pct.notna().all()
    save("A2_PRE_CALENDAR_STAGE_COMPOSITION.csv",calendar_table(e,ep))
    save("A2_PRE_OBSERVATION_STAGE_COMPOSITION.csv",observation_table(daily,ep))
    save("A2_STAGE_LST_RZSM_SUMMARY.csv",lst_rzsm(cal,daily))


if __name__=="__main__":
    main()

