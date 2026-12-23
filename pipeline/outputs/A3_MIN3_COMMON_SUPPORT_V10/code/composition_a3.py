"""Describe Primary retention, with A2 attributes and true daily calendar weather."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import numpy as np
import pandas as pd

from core_a3 import OUT,V49,V411,BLOCK,events,save,parquet
from weather_a3 import load_inputs
from day_inputs_a3 import FIELDS


def characteristics(e, numeric, category):
    rows=[]
    ret=e.MIN3_retained
    for key in numeric:
        stats=[]
        for sample in [True,False]:
            w=e.loc[ret.eq(sample),key]
            v=w.dropna()
            q=v.quantile([.25,.5,.75])
            stats.append(dict(sample="MIN3_RETAINED" if sample else "MIN3_NOT_RETAINED",n_events=len(w),
                              n_nonmissing=len(v),missing_fraction=w.isna().mean(),mean=v.mean(),
                              sd=v.std(ddof=1),p25=q[.25],median=q[.5],p75=q[.75],iqr=q[.75]-q[.25]))
        den=np.sqrt((stats[0]["sd"]**2+stats[1]["sd"]**2)/2)
        smd=(stats[0]["mean"]-stats[1]["mean"])/den if den>0 else np.nan
        rows.extend(dict(table="CONTINUOUS",variable=key,SMD_retained_minus_not=smd,**x) for x in stats)
    for key in category:
        v=e[key].astype("string").fillna("MISSING")
        counts=pd.crosstab(v,ret).reindex(columns=[True,False],fill_value=0)
        rates=counts/counts.sum(axis=0)
        for val,q in counts.iterrows():
            for sample in [True,False]:
                rows.append(dict(table="CATEGORICAL",variable=key,category=val,
                                 sample="MIN3_RETAINED" if sample else "MIN3_NOT_RETAINED",
                                 n_events=int(counts[sample].sum()),n_category=int(q[sample]),
                                 category_fraction=float(rates.at[val,sample]),
                                 proportion_diff_retained_minus_not=float(rates.at[val,True]-rates.at[val,False])))
    return pd.DataFrame(rows)


def meteo_windows(ev,wx):
    records={}
    for limb,role in enumerate(("FD","C0")):
        for phase,times in (("PRE",slice(0,25)),("POST1",slice(25,32))):
            z=wx[limb,:,times,:]
            mask=np.isfinite(z)
            s=np.where(mask,z,0).sum(axis=1,dtype=float)
            n=mask.sum(axis=1)
            avg=np.divide(s,n,out=np.full(s.shape,np.nan),where=n>0)
            for j,col in enumerate(FIELDS):
                records[f"{role}_{phase}_calendar_mean_{col}"]=avg[:,j]
                records[f"{role}_{phase}_calendar_n_{col}"]=n[:,j].astype(np.int8)
                if col=="precip_mm":
                    records[f"{role}_{phase}_calendar_total_precip_mm"]=np.where(n[:,j]==z.shape[1],s[:,j],np.nan)
    return pd.DataFrame(dict(event_id=ev.event_id,**records))


def main():
    gate=pd.read_parquet(OUT/"A3_E2_EVENT_PLATFORM_COMMON_SUPPORT.parquet")
    m0=gate[gate.model.eq("M0")].copy()
    m3=gate[gate.model.eq("M3")]
    m0["MIN3_platform_retained"]=m0.set_index(["event_id","source"]).index.isin(
        m3.set_index(["event_id","source"]).index)
    assert np.array_equal(m0.MIN3_platform_retained, m0.n_pre.ge(3)&m0.n_post.ge(3))
    m0["EP_reason"]=np.select([m0.MIN3_platform_retained,m0.n_pre.lt(3)&m0.n_post.lt(3),m0.n_pre.lt(3)],
                              ["MIN3_RETAINED","PRE_AND_POST1_LT3","PRE_LT3"],default="POST1_LT3")
    by=m0.assign(TERRA=m0.source.eq("TERRA"),AQUA=m0.source.eq("AQUA")).groupby("event_id",sort=True)
    sup=by.agg(primary_n_platforms=("source","size"),MIN3_n_platforms=("MIN3_platform_retained","sum"),
               primary_Terra=("TERRA","any"),primary_Aqua=("AQUA","any"),
               primary_PRE_refs=("n_pre","sum"),primary_POST1_refs=("n_post","sum"),
               primary_PRE_platform_average=("n_pre","mean"),primary_POST1_platform_average=("n_post","mean"))
    sup["MIN3_retained"]=sup.MIN3_n_platforms.gt(0)
    sup["Primary_platform_composition"]=np.select([sup.primary_n_platforms.eq(2),sup.primary_Terra],
                                                   ["BOTH","TERRA_ONLY"],default="AQUA_ONLY")
    obs,reason,primary,wx=load_inputs()
    w=meteo_windows(obs,wx)
    ev=events()
    featpath=V411/"V411_EVENT_PHYSICAL_FEATURES.parquet"
    feature=["pre_RootSM_32","pre_vpd_hourly_mean_kPa_32","pre_t2m_C_32","pre_precip_mm_32","pre_swdown_Wm2_32"]
    fh=pd.read_parquet(featpath,columns=["event_id",*feature])
    assert fh.event_id.is_unique and len(fh)==_fd_config.expected("selected_events")
    base=ev.merge(sup.reset_index(),on="event_id",validate="one_to_one").merge(
        w,on="event_id",validate="one_to_one").merge(fh,on="event_id",validate="one_to_one")
    assert len(base)==_fd_config.expected("primary_e2_events") and base.MIN3_retained.sum()==_fd_config.expected("min3_e2_events")
    numeric=["lon","lat","lag_days","duration_sustained_exit_pentads","low_percentile","decline_pct_per_pentad",
             "event_min_rzsm_SUST_spell_m3m3","calendar_P0","calendar_P1","calendar_P2","lc_valid_fraction",
             "primary_n_platforms","primary_PRE_refs","primary_POST1_refs","primary_PRE_platform_average",
             "primary_POST1_platform_average",*feature]
    numeric+=list(c for c in w if "_mean_" in c or "_total_" in c)
    categorical=["year","dry_onset_month","t0_month","tSM_month","lag_group",BLOCK,"lc_igbp_mode",
                 "Primary_platform_composition","pilot_group","calendar_stage_mask"]
    save("A3_SAMPLE_CHARACTERISTICS.csv",characteristics(base,numeric,categorical))
    parquet("A3_PRIMARY_EVENT_CHARACTERISTICS.parquet",base)
    ranks=m0.groupby(["source","EP_reason"],as_index=False).agg(n_platform_EP=("event_id","size"),n_events=("event_id","nunique"))
    ranks["partition"]="PRIMARY_EP_MIN3_DATE_THRESHOLD"
    ranks=ranks.rename(columns={"EP_reason":"category"})
    event_attr=sup.assign(category=np.select([sup.MIN3_n_platforms.eq(0),sup.MIN3_n_platforms.lt(sup.primary_n_platforms)],
                                              ["EVENT_LOST","EVENT_RETAINED_PLATFORM_LOSS"],
                                              default="EVENT_RETAINED_ALL_PLATFORMS"))
    ea=event_attr.groupby("category",as_index=False).agg(n_events=("MIN3_retained","size"))
    ea["partition"]="PRIMARY_EVENT_RETENTION"
    daily=pd.read_csv(OUT/"A3_CALENDAR_OBSERVATION_SUPPORT_REASON_COUNTS.csv")
    save("A3_OBSERVATION_SUPPORT_ATTRITION.csv",pd.concat([ranks,ea,daily],ignore_index=True))
    geo=pd.read_csv(V49/"V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv",usecols=[
        "site_id","lon","lat","analysis_grid","pilot_group","block_100km",BLOCK])
    q=base.groupby("site_id",as_index=False).agg(n_primary=("event_id","size"),n_MIN3=("MIN3_retained","sum"),
                                               n_primary_EP=("primary_n_platforms","sum"),
                                               n_MIN3_EP=("MIN3_n_platforms","sum"))
    geo=geo.merge(q,on="site_id",how="left",validate="one_to_one")
    cols=["n_primary","n_MIN3","n_primary_EP","n_MIN3_EP"]
    geo[cols]=geo[cols].fillna(0).astype(int)
    geo["event_retention"]=geo.n_MIN3.div(geo.n_primary.where(geo.n_primary.gt(0)))
    geo["status"]=np.select([~geo.analysis_grid,geo.n_primary.eq(0),geo.n_MIN3.eq(0)],
                            ["OUTSIDE_ANALYSIS_GRID","NO_PRIMARY","ALL_MIN3_LOST"],default="RETAINED")
    assert len(geo)==_fd_config.expected("intersecting_cells") and geo.n_primary.sum()==_fd_config.expected("primary_e2_events") and geo.n_MIN3.sum()==_fd_config.expected("min3_e2_events")
    save("A3_GRID_LEVEL_RETENTION.csv",geo)
    block=geo.groupby(BLOCK,as_index=False).agg(primary_events=("n_primary","sum"),MIN3_events=("n_MIN3","sum"),
        primary_grid_sites=("n_primary",lambda x:int(x.gt(0).sum())),MIN3_grid_sites=("n_MIN3",lambda x:int(x.gt(0).sum())),
        primary_EP=("n_primary_EP","sum"),MIN3_EP=("n_MIN3_EP","sum"))
    block["retention"]=block.MIN3_events.div(block.primary_events.where(block.primary_events.gt(0)))
    save("A3_BLOCK_LEVEL_RETENTION.csv",block)
    formal=pd.read_csv(V49/"V49_E1_E3_E2_SPATIAL_BLOCK_CI.csv")
    formal=formal[formal.endpoint.eq("E2")&formal.scale_km.isin([100,200])&formal.analysis.isin(["MAIN_COMMON_MIN1","MIN3"])]
    assert len(formal)==4
    save("A3_FROZEN_100_200KM_SENSITIVITY.csv",formal)
    print("A3 composition and spatial retention complete",flush=True)


if __name__=="__main__":
    main()

