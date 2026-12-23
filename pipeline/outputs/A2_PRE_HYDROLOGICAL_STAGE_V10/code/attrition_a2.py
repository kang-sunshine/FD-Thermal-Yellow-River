"""Account for platform and event attrition and prepare native-grid support data."""
import numpy as np
import pandas as pd

from core_a2 import OUT,GEO,PLATFORMS,parquet,save
from reconstruct_a2 import COMPONENTS


def day_union(frame,field):
    _,e=np.unique(frame.eid.to_numpy(),return_inverse=True)
    vector=np.zeros(e.max()+1,dtype=np.uint32)
    np.bitwise_or.at(vector,e,frame[field].to_numpy(dtype=np.uint32))
    return int(np.unpackbits(vector.view(np.uint8)).sum())


def support_table(data):
    out=[]
    for endpoint,e in data.groupby("endpoint"):
        for src in ("ALL",*PLATFORMS):
            z=e if src=="ALL" else e[e.source.eq(src)]
            common=z[z.m1_eligible]
            for mode,row in [("M0",z),("M1",common),("M2",common)]:
                p="restricted_pre_days" if mode=="M2" else "pre_days"
                key="restricted_pre_date_mask" if mode=="M2" else "pre_date_mask"
                out.append(dict(endpoint=endpoint,source=src,model=mode,n_events=row.eid.nunique(),
                                n_sites=row.site_id.nunique(),n_event_platforms=len(row),
                                n_blocks=row.block_200km.nunique(),
                                event_retention=row.eid.nunique()/z.eid.nunique(),
                                event_platform_retention=len(row)/len(z),
                                site_retention=row.site_id.nunique()/z.site_id.nunique(),
                                n_PRE_event_platform_date_refs=int(row[p].sum()),
                                n_POST1_event_platform_date_refs=int(row.post_days.sum()),
                                n_PRE_unique_event_dates=day_union(row,key),n_POST1_unique_event_dates=day_union(row,"post_date_mask"),
                                n_PRE_dates_per_EP_mean=row[p].mean(),n_PRE_dates_per_EP_median=row[p].median(),
                                n_POST1_dates_per_EP_mean=row.post_days.mean(),n_POST1_dates_per_EP_median=row.post_days.median(),
                                minimum_observed_PRE_dates=int(row[p].min()),
                                min_formal_dates_PRE=1,min_formal_dates_POST1=1,
                                no_change_POST1_M1_M2=True if mode!="M0" else None))
    return pd.DataFrame(out)


def unique_reason(vals):
    return vals.iloc[0] if vals.nunique()==1 else "MULTIPLE_PLATFORM_REASONS"


def disposition(data):
    keys=["endpoint","eid"]
    by=data.groupby(keys,sort=True)
    s=by.agg(retained=("m1_eligible","any"),n_M0_EP=("source","size"),n_M1_EP=("m1_eligible","sum"),
             attributed_reason=("main_EP_disposition",unique_reason)).reset_index()
    x=data.drop_duplicates(keys).merge(s,on=keys,validate="one_to_one")
    x["retention_class"]=np.select([~x.retained,x.n_M0_EP.ne(x.n_M1_EP)],
                                  ["EXCLUDED","RETAINED_WITH_PLATFORM_LOSS"],default="RETAINED_ALL_PLATFORMS")
    x["event_main_disposition"]=np.where(x.retained,x.retention_class,x.attributed_reason)
    flags=data.groupby(keys)[[k for k in data if k.startswith("flag_")]].any().reset_index()
    return x.drop(columns=[k for k in x if k.startswith("flag_")]).merge(flags,on=keys,validate="one_to_one")


def count(e):
    retained=e[e.retained]
    lost=e[~e.retained]
    return dict(n_events_m0=len(e),n_events_m1=len(retained),n_events_lost=len(lost),
                n_sites_m0=e.site_id.nunique(),n_sites_m1=retained.site_id.nunique(),
                n_sites_lost=e.site_id.nunique()-retained.site_id.nunique(),n_sites_with_excluded_events=lost.site_id.nunique(),
                n_EP_m0=int(e.n_M0_EP.sum()),n_EP_m1=int(e.n_M1_EP.sum()),
                event_retention=len(retained)/len(e) if len(e) else np.nan,
                event_platform_retention=e.n_M1_EP.sum()/e.n_M0_EP.sum() if len(e) else np.nan,
                n_events_retained_with_platform_loss=int(e.retention_class.eq("RETAINED_WITH_PLATFORM_LOSS").sum()))


def attrition_table(ep,e):
    rows=[]
    for end,z in e.groupby("endpoint"):
        d=ep[ep.endpoint.eq(end)]
        rows.append(dict(endpoint=end,unit="EVENT",table="TOTAL",group="ALL",**count(z)))
        for label,r in d.groupby("main_EP_disposition"):
            rows.append(dict(endpoint=end,unit="EVENT_PLATFORM",table="MUTUALLY_EXCLUSIVE_REASON",group=label,
                             n_EP=len(r),n_events_either_platform=r.eid.nunique(),n_sites=r.site_id.nunique(),
                             fraction_of_EP=len(r)/len(d)))
        for (s,label),r in d.groupby(["source","main_EP_disposition"]):
            rows.append(dict(endpoint=end,unit="EVENT_PLATFORM",source=s,table="MUTUALLY_EXCLUSIVE_REASON",group=label,
                             n_EP=len(r),n_events_either_platform=r.eid.nunique(),n_sites=r.site_id.nunique(),
                             fraction_of_EP=len(r)/len(d[d.source.eq(s)])))
        for label,r in z.groupby("event_main_disposition"):
            rows.append(dict(endpoint=end,unit="EVENT",table="MUTUALLY_EXCLUSIVE_REASON",group=label,**count(r)))
        for field in [f for f in d if f.startswith("flag_")]:
            x=d[d[field]]
            rows.append(dict(endpoint=end,unit="EVENT_PLATFORM",table="OVERLAPPING_FLAGS",group=field,
                             n_EP=len(x),n_events_either_platform=x.eid.nunique(),n_sites=x.site_id.nunique(),
                             fraction_of_EP=len(x)/len(d)))
        for field in ("year","tSM_month","t0_month","dry_onset_month","lag_group","lc_igbp_mode","block_200km","pilot_group"):
            for val,r in z.groupby(field,dropna=False):
                rows.append(dict(endpoint=end,unit="EVENT",table="REPRESENTATIVENESS",stratum=field,
                                 group=val if not pd.isna(val) else "MISSING",**count(r)))
        metrics=["lag_days","lon","lat","decline_pct_per_pentad","low_percentile",
                 "duration_sustained_exit_pentads","event_min_rzsm_SUST_spell_m3m3","lc_valid_fraction"]
        for field in metrics:
            for label,x in (("RETAINED",z[z.retained]),("EXCLUDED",z[~z.retained])):
                w=x[field]
                rows.append(dict(endpoint=end,unit="EVENT",table="CONTINUOUS_ATTRIBUTES",stratum=field,
                                 group=label,n_obs=w.count(),n_missing=w.isna().sum(),
                                 mean=w.mean(),median=w.median(),sd=w.std(ddof=1),
                                 p25=w.quantile(.25),p75=w.quantile(.75)))
    return pd.DataFrame(rows)


def support_grid(events):
    geo=pd.read_csv(GEO,usecols=["site_id","lon","lat","block_200km","analysis_grid","pilot_group"])
    rows=[]
    for end,q in events.groupby("endpoint"):
        book=[]
        for site,e in q.groupby("site_id",sort=False):
            book.append(dict(site_id=site,**count(e)))
        sites=geo.merge(pd.DataFrame(book),on="site_id",how="left",validate="one_to_one").assign(endpoint=end)
        counts=[k for k in sites if k.startswith("n_")]
        n=sites.n_events_m0
        sites["status"]=np.select([~sites.analysis_grid,n.isna(),sites.n_events_m1.eq(0)],
                                  ["OUTSIDE_FROZEN_ANALYSIS_GRID","NO_M0_ENDPOINT","ALL_M0_EVENTS_LOST"],default="RETAINED")
        sites[counts]=sites[counts].fillna(0).astype(int)
        assert sites.n_events_m0.sum()==len(q) and sites.n_events_m1.sum()==q.retained.sum()
        rows.append(sites)
    return pd.concat(rows,ignore_index=True)


def main():
    path=OUT/"A2_EVENT_PLATFORM_RESTRICTED_PRE.parquet"
    ep=pd.read_parquet(path)
    e=disposition(ep)
    leave=[k for k in e if k.endswith(("_PRE","_POST1","_change","_mask")) or k in ("source","PRE","POST1","M0","M1","M2")
           or k.startswith("n_P") or k.endswith(("_days","_raw_QA50")) and k not in ("lag_days",)]
    parquet("A2_EVENT_ATTRITION_DETAIL.parquet",e.drop(columns=leave))
    save("A2_RESTRICTED_PRE_COMMON_SUPPORT.csv",support_table(ep))
    save("A2_SAMPLE_ATTRITION.csv",attrition_table(ep,e))
    save("A2_GRID_LEVEL_SUPPORT.csv",support_grid(e))


if __name__=="__main__":
    main()

