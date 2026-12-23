"""A2 frozen inputs, physical-date indexing, and independently rebuilt daily supports."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
V42, V47, V48, V49 = [next(ROOT.glob(f"V{v}_FULL*")) for v in (42,47,48,49)]
PHASE = V47 / "phase1"
EVENT = V48 / "V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet"
C0 = V49 / "V49_FROZEN_C0_EVENT_REGISTRY.parquet"
GEO = V49 / "V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv"
LC = ROOT / "FD_PAPER_FIGURE_DATA_F1/01_STUDY_AREA_AND_GRID/F1_LANDCOVER_NATIVE_GRID_YEAR_2001_2024.parquet"
REL = np.r_[np.arange(-30, -5), np.arange(4, 11)]
PRE = REL < 0
POST = ~PRE
ORIGIN = np.datetime64("2001-01-01", "D")
CALENDAR = np.arange(ORIGIN, np.datetime64("2026-01-01", "D"))
START = np.searchsorted(CALENDAR, np.arange(ORIGIN.astype("datetime64[Y]"),
                                             np.datetime64("2027","Y")).astype("datetime64[D]"))
DAYS = len(CALENDAR)
PLATFORMS = ("TERRA","AQUA")
MINIMUM = {"E1":1,"E2":1,"E3":1}
LAGS = ["L0","L1","L2","L3"]
EPS = 1e-10


def save(name, obj):
    pd.DataFrame(obj).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def parquet(name, frame):
    frame.to_parquet(OUT / name, index=False, compression="zstd")


def sha(path):
    with Path(path).open("rb") as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def days(values):
    dates = pd.to_datetime(values).to_numpy(dtype="datetime64[D]")
    ix = (dates - ORIGIN).astype(np.int64)
    ix[np.isnat(dates)] = -10000
    return ix.astype(np.int32)


def date_at(index):
    result = ORIGIN + np.asarray(index).astype("timedelta64[D]")
    return np.where(np.asarray(index)>=0,result,np.datetime64("NaT"))


def stage(d, onset, t0, sm):
    return np.select([d<onset, d<t0, d<sm],[0,1,2], default=-1).astype(np.int8)


def frozen():
    ev = pd.read_parquet(EVENT)
    frozen_c = pd.read_parquet(C0,columns=["event_id","site_id","anchor","control_id","control_anchor","control_year"])
    cv = pd.read_csv(V42 / "ACTUAL_MODIS_DEMAND/V42_FIXED_C0_CANDIDATES_AND_RANK1.csv")
    cv = cv[cv.reference_type.eq("C0") & cv["rank"].eq(1)]
    assert len(ev)==_fd_config.expected("selected_events") and ev.event_id.is_unique and ev.priority_for_thermal.all() and not ev.pilot_group.eq("BLIND12").any()
    assert len(frozen_c)==len(cv)==_fd_config.expected("rank_one_references") and frozen_c.event_id.is_unique and cv.event_id.is_unique
    check = frozen_c.merge(cv,on=["event_id","site_id"],validate="one_to_one",suffixes=("","_source"))
    assert len(check)==_fd_config.expected("rank_one_references") and not check.selection_uses_LST.any()
    for key in ("control_anchor","control_year"):
        assert pd.Series(check[key].astype(str)).eq(check[key+"_source"].astype(str)).all()
    assert check.anchor.eq(pd.to_datetime(check.event_anchor)).all()
    ev = ev.merge(frozen_c.drop(columns="anchor"),on=["event_id","site_id"],how="left",validate="one_to_one")
    ev["dry_onset"]=pd.to_datetime(ev.dry_onset)
    ev["t0"]=pd.to_datetime(ev.t0_sustained_ge20)
    ev["tSM"]=pd.to_datetime(ev.tSM_sustained_ge40)
    assert ev["tSM"].eq(ev.anchor).all()
    ev["lag_days"]=(ev.tSM-ev.t0).dt.days
    assert ev.dry_onset.lt(ev.t0).all() and ev.t0.le(ev.tSM).all()
    assert ev.lag_days.eq(ev.termination_to_SM_calendar_days).all()
    lag = ev.lag_days
    assert not lag.mod(5).ne(0).any(),"non-pentad lag: stop and resolve the pre-data definition"
    ev["lag_group"] = np.select([lag.eq(0),lag.between(5,15),lag.between(20,30),lag.gt(30)],LAGS,default="")
    assert ev.lag_group.isin(LAGS).all()
    lock = dict(scope="before accessing A2 thermal endpoints", calendar_events=len(ev), control_rank1=len(cv),
                t0="t0_sustained_ge20",tSM="tSM_sustained_ge40", phase_ranges={"PRE":[-30,-6],"POST1":[4,10]},
                lag_groups={"L0":[0,0],"L1":[5,15],"L2":[20,30],"L3":[35,int(lag.max())]},
                lag_counts_by_day={str(k):int(v) for k,v in lag.value_counts().sort_index().items()},
                coanchors=int(lag.eq(0).sum()), nonmultiples_of_5=0,
                V48_registry_sha256=sha(EVENT), V49_C0_SHA256=sha(C0), V42_rank1_match_sha256=sha(V42 / "ACTUAL_MODIS_DEMAND/V42_FIXED_C0_CANDIDATES_AND_RANK1.csv"))
    path=OUT / "A2_HYDROLOGICAL_RULE_LOCK.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==lock
    else:
        path.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8")
    ev["tSM_month"]=ev.tSM.dt.month
    ev["t0_month"]=ev.t0.dt.month
    ev["dry_onset_month"]=ev.dry_onset.dt.month
    geo=pd.read_csv(GEO,usecols=["site_id","block_200km","analysis_grid"])
    ev=ev.merge(geo,on="site_id",validate="many_to_one")
    assert len(ev)==_fd_config.expected("selected_events") and ev.analysis_grid.all() and ev.block_200km.notna().all()
    land=pd.read_parquet(LC,columns=["site_id","landcover_year","lc_igbp_mode","lc_valid_fraction"])
    ev=ev.merge(land,left_on=["site_id","year"],right_on=["site_id","landcover_year"],how="left",validate="many_to_one")
    ev["eid"]=np.arange(len(ev),dtype=np.int32)
    return ev


def maps(ev):
    dates=days(ev.tSM)[:,None]+REL[None,:]
    dates_c0=days(ev.control_anchor)[:,None]+REL[None,:]
    stages=stage(dates,days(ev.dry_onset)[:,None],days(ev.t0)[:,None],days(ev.tSM)[:,None])
    assert (stages[:,PRE]>=0).all() and (stages[:,POST]==-1).all()
    return dates,dates_c0,stages


def extract_stream(src,period,ev,dates,dates_c0):
    """Read each source-year once. Mandatory V48 overlay also replaces missing values."""
    sid=pd.Index(pd.read_csv(PHASE / "analysis_grid.csv",usecols=["site_id"]).site_id)
    sites=sid.get_indexer(ev.site_id)
    assert (sites>=0).all()
    offset=int(src=="AQUA" and period=="night")
    stream=(2 if src=="AQUA" else 0)+(1 if period=="night" else 0)
    req_dates=[dates]
    if period=="day":
        req_dates.append(dates_c0)
    actual=[np.full(m.shape,np.nan,dtype=np.float32) for m in req_dates]
    raw=[np.zeros(m.shape,dtype=bool) for m in req_dates]
    audit=[]
    for i in range(25):
        year=2001+i
        end=min(START[i+1],DAYS)
        demand=[(m-offset>=START[i])&(m-offset<end) for m in req_dates]
        if not any(s.any() for s in demand):
            continue
        cols=["site_id","source_date","physical_date","anomaly_C"]
        cube=np.full((end-START[i],len(sid)),np.nan,dtype=np.float32)
        touched=set()
        lo=min(int(m[s].min()) for m,s in zip(req_dates,demand) if s.any())-offset
        hi=max(int(m[s].max()) for m,s in zip(req_dates,demand) if s.any())-offset
        filters=[("source_date",">=",pd.Timestamp(CALENDAR[lo]).to_pydatetime()),
                 ("source_date","<=",pd.Timestamp(CALENDAR[hi]).to_pydatetime())]
        for origin,folder in [("V47_BASE",PHASE/"anomalies"),("V48_OVERLAY",V48/"corrected_anomaly_overrides")]:
            path=folder / f"stream_{stream}/{year}.parquet"
            d=pd.read_parquet(path,columns=cols,filters=filters)
            source=days(d.source_date)
            target=days(d.physical_date)
            pos=sid.get_indexer(d.site_id)
            assert (target-source==offset).all() and (pos>=0).all() and not d.duplicated(["source_date","site_id"]).any()
            cube[source-START[i],pos]=d.anomaly_C.to_numpy(dtype=np.float32)
            audit.append(dict(stream=stream,year=year,layer=origin,path=str(path),rows=len(d),
                              used_source_dates_span_start=str(CALENDAR[lo]),used_source_dates_span_end=str(CALENDAR[hi])))
        raw_path=PHASE/f"source_index/{year}/{src}_{period}.npz"
        with np.load(raw_path) as a:
            raw_ok=a["eligible"]
            rd=pd.DatetimeIndex(a["dates"])
            assert np.array_equal(rd.to_numpy(dtype="datetime64[D]"),CALENDAR[START[i]:START[i]+len(rd)])
        audit.append(dict(stream=stream,year=year,layer="V47_RAW_QA50",path=str(raw_path),rows=int(raw_ok.sum())))
        for dest,rdest,m,s in zip(actual,raw,req_dates,demand):
            x,y=np.where(s)
            day=m[x,y]-offset-START[i]
            dest[x,y]=cube[day,sites[x]]
            rdest[x,y]=raw_ok[day,sites[x]]
    for a,b in zip(actual,raw):
        assert not (np.isfinite(a)&~b).any()
    return actual,raw,audit


def load_rzsm(ev,dates,dates_c0):
    """Use frozen scored pentads; join daily dates to actual [start,next_start) intervals."""
    sid=pd.Index(ev.site_id.unique())
    site_ix=sid.get_indexer(ev.site_id)
    values=np.full((len(sid),24*73),np.nan,dtype=np.float32)
    bases=np.full(values.shape,-1,dtype=np.int16)
    chunks=sorted((V42/"processed/event_chunks").glob("chunk*/scores.parquet"))
    mapping=[]
    for p in chunks:
        d=pd.read_parquet(p,columns=["site_id","year","pentad","pentad_start","sm_percentile","baseline_n"])
        mapping.append(d[["year","pentad","pentad_start"]].drop_duplicates())
        pos=sid.get_indexer(d.site_id)
        take=pos>=0
        pos=pos[take]
        d=d[take]
        col=(d.year.to_numpy()-2001)*73+d.pentad.to_numpy()-1
        assert np.isnan(values[pos,col]).all() and not d.duplicated(["site_id","year","pentad"]).any()
        values[pos,col]=d.sm_percentile
        bases[pos,col]=d.baseline_n
    c=pd.concat(mapping,ignore_index=True).drop_duplicates().sort_values(["year","pentad"]).reset_index(drop=True)
    assert len(c)==24*73 and not c.duplicated(["year","pentad"]).any()
    assert np.isfinite(values).all() and (bases>0).all()
    start=days(c.pentad_start)
    assert (np.diff(start)>0).all() and start[0]==0
    stop=START[24]
    c["pentad_end_inclusive"]=date_at(np.r_[start[1:],stop]-1)
    c["n_calendar_days"]=np.r_[start[1:],stop]-start
    save("A2_RZSM_FROZEN_PENTAD_CALENDAR.csv",c)
    # Anchors are exactly the frozen pentad starts.
    for d in (ev.dry_onset,ev.t0,ev.tSM):
        assert np.isin(days(d),start).all()
    out=[]
    for d in (dates,dates_c0):
        idx=np.searchsorted(start,d,side="right")-1
        valid=(d>=0)&(d<stop)
        q=values[site_ix[:,None],np.maximum(idx,0)]
        q[~valid]=np.nan
        ref=np.where(valid,idx,-1).astype(np.int16)
        out.extend([q, ref])
    return out


if __name__=="__main__":
    e=frozen()
    print(e.groupby("lag_group").lag_days.agg(["count","min","max"]).to_string())

