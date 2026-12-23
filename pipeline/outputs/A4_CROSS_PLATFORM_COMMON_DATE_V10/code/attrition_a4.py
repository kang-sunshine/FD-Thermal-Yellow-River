"""Keep structural product availability and observed per-platform support distinct."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import numpy as np
import pandas as pd

from core_a4 import OUT,A2,V49,PHASE,BLOCK,STUDIES,WINDOWS,read,save,parquet,sha,LOCK


def aqua_product_calendar():
    calendar={}
    for period in ("day","night"):
        dates=[]
        for year in range(2001,2026):
            p=PHASE/f"source_index/{year}/AQUA_{period}.npz"
            if p.exists():
                with np.load(p) as q:
                    d=pd.DatetimeIndex(q["dates"][q["present"]])
                if period=="night":
                    d=d+pd.Timedelta(days=1)
                dates.extend(d)
        calendar[period]=pd.DatetimeIndex(dates).unique().sort_values()
    return calendar["day"].intersection(calendar["night"]).sort_values()


def official_pool():
    e=pd.read_parquet(A2/"A2_EVENT_CALENDAR_STAGE_COUNTS.parquet")
    w=read("A4_OFFICIAL_E3_PLATFORM_SUPPORT_COUNTS.parquet")
    b=w.assign(valid=w.value.notna()).pivot(index="event_id",columns="source",
        values=["valid","n_pre","n_post"]).reindex(e.event_id)
    for field in ("valid","n_pre","n_post"):
        for p in ("TERRA","AQUA"):
            e[f"{p}_{field}"]=b[(field,p)].to_numpy()
    t=e.TERRA_valid.astype(bool)
    a=e.AQUA_valid.astype(bool)
    catalogue=aqua_product_calendar()
    e["first_POSSIBLE_AQUA_pair"]=catalogue[0]
    assert catalogue[0]>=pd.Timestamp("2002-07-04")
    pre=e.tSM-pd.Timedelta(days=6)
    post=e.tSM+pd.Timedelta(days=10)
    no_pre=pre.lt(catalogue[0])
    no_post=post.lt(catalogue[0])
    e["AQUA_launch_excludes_PRE_or_POST1"]=no_pre|no_post
    for window,(lo,hi) in {"PRE":(-30,-6),"POST1":(4,10)}.items():
        dates=e.tSM.to_numpy(dtype="datetime64[D]")[:,None]+np.arange(lo,hi+1).astype("timedelta64[D]")[None,:]
        e[f"AQUA_product_available_dates_{window}"]=np.isin(dates,catalogue.to_numpy(dtype="datetime64[D]")).sum(axis=1)
    missing=e.AQUA_product_available_dates_PRE.eq(0)|e.AQUA_product_available_dates_POST1.eq(0)
    e["initial_disposition"]=np.select([a&t,no_pre|no_post,missing,t&~a,a&~t],
        ["BOTH_E3","AQUA_STARTUP_NO_POSSIBLE_PAIR_IN_WINDOW","AQUA_SOURCE_DATES_NO_POSSIBLE_PAIR_IN_WINDOW",
         "ONLY_TERRA_E3","ONLY_AQUA_E3"],default="NEITHER_PLATFORM_E3")
    assert len(e)==_fd_config.expected("selected_events") and int((t&a).sum())==_fd_config.expected("both_satellites_events") and not (a&missing).any()
    return e


def nrecord(e,label=""):
    return dict(n_events=len(e),n_sites=e.site_id.nunique(),n_blocks=e[BLOCK].nunique())


def joint_pool(e):
    support=read("A4_COMMON_EVENT_MEMBERSHIP.parquet")
    p0=e[e.initial_disposition.eq("BOTH_E3")].merge(support[["event_id","MIN1","MIN2","MIN3","common_PRE","common_POST1",
        "both_windows_equal"]],on="event_id",validate="one_to_one")
    assert len(p0)==_fd_config.expected("both_satellites_events")
    for rule in [1,2,3]:
        a=p0.common_PRE.lt(rule)
        b=p0.common_POST1.lt(rule)
        p0[f"MIN{rule}_reason"]=np.select([a&b,a,b],["BOTH_WINDOWS_BELOW_MIN","PRE_BELOW_MIN","POST1_BELOW_MIN"],
                                         default="RETAINED")
        assert p0[f"MIN{rule}"].eq(p0[f"MIN{rule}_reason"].eq("RETAINED")).all()
    p0["P0"]=True
    p0["P1"]=p0.MIN1
    p0["P2"]=p0.MIN1
    p0["P3_MIN2"]=p0.MIN2
    p0["P3_MIN3"]=p0.MIN3
    return p0


def rows_initial(e,q):
    rows=[]
    for group,part in e.groupby("initial_disposition"):
        rows.append(dict(table="FROZEN_EVENTS_TO_P0",category=group,n_total=len(e),fraction=len(part)/len(e),
                         **nrecord(part)))
    flags=("AQUA_launch_excludes_PRE_or_POST1","TERRA_valid","AQUA_valid")
    for key in flags:
        part=e[e[key].astype(bool)]
        rows.append(dict(table="BASE_NONEXCLUSIVE_FLAGS",category=key,n_total=len(e),fraction=len(part)/len(e),
                         **nrecord(part)))
    for lo in (1,2,3):
        z=q if lo==1 else q[q.MIN1]
        for group,part in z.groupby(f"MIN{lo}_reason"):
            rows.append(dict(table="P0_TO_P2" if lo==1 else f"P2_TO_P3_MIN{lo}",category=group,n_total=len(z),
                             fraction=len(part)/len(z),**nrecord(part)))
    return rows


def strata(q,d):
    result=[]
    metrics=["lag_days","lat","lon","common_PRE","common_POST1",
             "TERRA_n_pre","TERRA_n_post","AQUA_n_pre","AQUA_n_post"]
    base_fields=["year","tSM_month","t0_month","dry_onset_month","lag_group","lc_igbp_mode",BLOCK,"pilot_group"]
    for study in STUDIES:
        q0=q[q[study]]
        rec=nrecord(q0)
        ds=d[d.event_id.isin(q0.event_id)]
        for field in base_fields:
            g=q0.groupby(field,dropna=False)
            den=q.groupby(field,dropna=False).size()
            for name,s in g:
                result.append(dict(table="CATEGORICAL",study=study,variable=field,category=name if pd.notna(name) else "MISSING",
                                   fraction=len(s)/len(q0),retention_from_P0=len(s)/den.loc[name],**nrecord(s)))
        for key in metrics:
            v=q0[key]
            result.append(dict(table="CONTINUOUS",study=study,variable=key,mean=v.mean(),median=v.median(),
                               p25=v.quantile(.25),p75=v.quantile(.75),**rec))
        for win,s in ds.groupby("window"):
            if study in ("P0","P1"):
                mode=["Terra_dates","Aqua_dates","common_dates","union_dates"]
            else:
                mode=["common_dates"]
            for k in mode:
                v=s[k]
                result.append(dict(table="DATES_USED",study=study,variable=k,category=win,mean=v.mean(),
                                   median=v.median(),p25=v.quantile(.25),p75=v.quantile(.75),
                                   n_date_references=int(v.sum()),**rec))
    return result


def grids(p0,details):
    g=pd.read_csv(V49/"V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv",
                  usecols=["site_id","lon","lat","analysis_grid","pilot_group",BLOCK])
    c=p0.groupby("site_id",as_index=False)[list(STUDIES)].sum().rename(columns={k:"n_"+k for k in STUDIES})
    for study in ("P0","P2","P3_MIN2","P3_MIN3"):
        s=details[details.event_id.isin(p0.loc[p0[study],"event_id"])]
        for win in WINDOWS:
            d=s[s.window.eq(win)]
            columns=["common_dates"] if study!="P0" else ["common_dates","Terra_dates","Aqua_dates","union_dates"]
            u=d.groupby("site_id",as_index=False)[columns].sum().rename(columns={k:f"{study}_{win}_{k}" for k in columns})
            c=c.merge(u,on="site_id",how="left",validate="one_to_one")
    g=g.merge(c,on="site_id",how="left",validate="one_to_one")
    num=[c for c in c if c!="site_id"]
    g[num]=g[num].fillna(0).astype(int)
    g["status"]=np.select([~g.analysis_grid,g.n_P0.eq(0),g.n_P2.eq(0)],
                          ["OUTSIDE_FROZEN_ANALYSIS","NO_P0","NO_P2_AMONG_P0"],default="P2_SUPPORTED")
    for study in STUDIES[1:]:
        g[f"{study}_event_retention"]=g["n_"+study]/g.n_P0.where(g.n_P0.gt(0))
    assert len(g)==_fd_config.expected("intersecting_cells")
    for study in STUDIES:
        assert g["n_"+study].sum()==int(p0[study].sum())
    return g


def main():
    e=official_pool()
    q=joint_pool(e)
    d=read("A4_EVENT_DATE_SUPPORT.parquet")
    save("A4_SAMPLE_ATTRITION.csv",rows_initial(e,q)+strata(q,d))
    save("A4_GRID_LEVEL_RETENTION.csv",grids(q,d))
    parquet("A4_FROZEN_EVENT_SAMPLE_ATTRITION_DETAIL.parquet",e[["event_id","site_id","year",
        "TERRA_valid","AQUA_valid","AQUA_launch_excludes_PRE_or_POST1","AQUA_product_available_dates_PRE",
        "AQUA_product_available_dates_POST1","first_POSSIBLE_AQUA_pair","initial_disposition"]])
    print(q[list(STUDIES)].sum().to_dict())


if __name__=="__main__":
    main()

