"""Extract only the rank1 calendar windows from native daily LST support and ERA rasters."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

from core_a3 import (OUT,V47,V48,PHASE,REL,PLATFORMS,events,days,date_at,save,parquet)
from core_a2 import CALENDAR,START

FIELDS=("t2m_C","td2m_C","tmax_C","tmin_C","precip_mm","u10_ms","v10_ms","swdown_Wm2",
        "netSW_Wm2","netLW_Wm2","latent_down_Wm2","sensible_down_Wm2","vpd_hourly_mean_kPa")
REASON_LABELS=["O1_VALID","PRODUCT_DATE_NOT_PRESENT","CANDIDATE_COVERAGE_LT_0_50",
               "CANDIDATE_FRACTION_MISSING","CANDIDATE_LST_OR_TIME_INVALID","QA50_NO_SEASONAL_ANOMALY",
               "QA50_SUPPORT_UNCLASSIFIED","OUTSIDE_SOURCE_TIME_RANGE"]
FD, C0=0,1


def needs(dates,i,stop=None):
    end=START[i+1] if stop is None else stop
    return (dates>=START[i])&(dates<end)


def anomaly_mask(i,src,demand_dates,sites,nsites,log):
    yy=2001+i
    need=needs(demand_dates,i)
    lo=int(demand_dates[need].min())
    hi=int(demand_dates[need].max())
    stream=0 if src=="TERRA" else 2
    window=[("source_date",">=",pd.Timestamp(CALENDAR[lo]).to_pydatetime()),
            ("source_date","<=",pd.Timestamp(CALENDAR[hi]).to_pydatetime())]
    cube=np.zeros((START[i+1]-START[i],nsites),bool)
    for layer,folder in [("V47",PHASE/"anomalies"),("V48_PATCH",V48/"corrected_anomaly_overrides")]:
        p=folder/f"stream_{stream}/{yy}.parquet"
        d=pd.read_parquet(p,columns=["site_id","source_date","physical_date","anomaly_C"],filters=window)
        source=days(d.source_date)
        physical=days(d.physical_date)
        ix=sites.get_indexer(d.site_id)
        assert np.array_equal(source,physical) and (ix>=0).all() and not d.duplicated(["source_date","site_id"]).any()
        cube[source-START[i],ix]=np.isfinite(d.anomaly_C.to_numpy())
        log.append(dict(year=yy,platform=src,input_type=layer,path=str(p),rows=len(d)))
    return cube


def observed(dates,cell,sites):
    result=np.full((2,*dates.shape),len(REASON_LABELS)-1,dtype=np.uint8)
    log=[]
    for si,src in enumerate(PLATFORMS):
        for i in range(25):
            need=needs(dates,i)
            if not need.any():
                continue
            cube=anomaly_mask(i,src,dates,sites,len(sites),log)
            p=PHASE/f"source_index/{2001+i}/{src}_day.npz"
            with np.load(p) as z:
                rd=days(pd.Series(z["dates"]))
                assert np.array_equal(rd,np.arange(START[i],START[i]+len(rd)))
                available=needs(dates,i,START[i]+len(rd))
                a,e,k=np.where(available)
                r=dates[a,e,k]-START[i]
                s=cell[e]
                finite=cube[r,s]
                present=z["present"][r]
                qc=z["eligible"][r,s]
                fraction=z["fraction"][r,s]
                candidate=z["candidate"][r,s]
                hour=z["hour"][r,s]
            assert (finite<=qc).all() and (qc<=present).all()
            reason=np.select([finite,~present,np.isfinite(fraction)&(fraction<.5),~np.isfinite(fraction),
                              ~np.isfinite(candidate)|~np.isfinite(hour)|(hour<0)|(hour>24),qc],
                             [0,1,2,3,4,5],default=6)
            result[si,a,e,k]=reason
            log.append(dict(year=2001+i,platform=src,input_type="SOURCE_QA50_DAY",path=str(p),rows=len(r)))
        print("Raw/QA50/seasonal support read:",src,flush=True)
    return result,log


def weather(dates,ee):
    arr=np.full((*dates.shape,len(FIELDS)),np.nan,dtype=np.float32)
    raw=pd.read_csv(V47/"V47_ALL_DATASET_MANIFEST.csv")
    cat=raw[raw["product"].isin(["ERA_DAILY13","ERA_2025_BUFFER"])].drop_duplicates(["year","sha256"])
    assert not cat.year.duplicated().any()
    audit=[]
    for i in range(25):
        demand=needs(dates,i)
        if not demand.any():
            continue
        year=2001+i
        q=cat[cat.year.eq(year)]
        if len(q)!=1 or not Path(str(q.iloc[0].path)).exists():
            audit.append(dict(year=year,variable="ALL",status="DAILY_RASTER_MISSING",n_requested=int(demand.sum())))
            continue
        p=q.iloc[0].path
        with rasterio.Env(GDAL_CACHEMAX=96<<20),rasterio.open(p) as ds:
            assert ds.crs.to_epsg()==4326
            r,c=rasterio.transform.rowcol(ds.transform,ee.lon,ee.lat)
            center=rasterio.transform.xy(ds.transform,r,c)
            assert np.allclose(center[0],ee.lon,atol=1e-7,rtol=0) and np.allclose(center[1],ee.lat,atol=1e-7,rtol=0)
            r,c=np.asarray(r),np.asarray(c)
            assert (r>=0).all() and (r<ds.height).all() and (c>=0).all() and (c<ds.width).all()
            mapping={label:i for i,label in enumerate(ds.descriptions,1)}
            assert len(mapping)==ds.count and None not in mapping
            keys=np.unique(dates[demand])
            for field in FIELDS:
                n=sum(pd.Timestamp(CALENDAR[k]).strftime("%Y%m%d")+"_"+field not in mapping for k in keys)
                audit.append(dict(year=year,variable=field,status="MATCHED_UTC_DAILY" if n==0 else "DAILY_BAND_MISSING",
                                  n_requested_dates=len(keys),n_missing_dates=n,path=p,sha256=q.iloc[0].sha256))
            for chunk in np.array_split(keys,(len(keys)+11)//12):
                names=[pd.Timestamp(CALENDAR[k]).strftime("%Y%m%d")+"_"+field for k in chunk for field in FIELDS]
                hit=[j for j,name in enumerate(names) if name in mapping]
                if not hit:
                    continue
                f=np.full((len(names),ds.height,ds.width),np.nan,dtype=np.float32)
                f[hit]=ds.read([mapping[names[j]] for j in hit])
                f[f==ds.nodata]=np.nan
                f=f.reshape(len(chunk),len(FIELDS),ds.height,ds.width)
                need=demand&np.isin(dates,chunk)
                a,e,j=np.where(need)
                block=np.searchsorted(chunk,dates[a,e,j])
                arr[a,e,j,:]=f.transpose(0,2,3,1)[block,r[e],c[e],:]
        print("ERA daily weather matched",year,len(keys),flush=True)
    return arr,audit


def main():
    ev=events()
    ev=ev[ev.control_id.notna()].sort_values("event_id").reset_index(drop=True)
    assert len(ev)==_fd_config.expected("rank_one_references")
    g=pd.read_csv(PHASE/"analysis_grid.csv",usecols=["site_id"])
    sites=pd.Index(g.site_id)
    loc=sites.get_indexer(ev.site_id)
    assert (loc>=0).all()
    dates=np.stack([days(ev.tSM)[:,None]+REL,days(ev.control_anchor)[:,None]+REL])
    reason,qaudit=observed(dates,loc,sites)
    # Pin every rebuilt Primary EP and joint-date key to the saved official references.
    support=pd.read_parquet(OUT/"A3_E2_EVENT_PLATFORM_COMMON_SUPPORT.parquet",filters=[("model","=","M0")])
    refs=pd.read_parquet(OUT/"A3_E2_PRIMARY_COMMON_DATE_KEYS.parquet")
    p=np.zeros((2,len(ev)),bool)
    keys=pd.Index(ev.event_id)
    audit=[]
    for si,src in enumerate(PLATFORMS):
        a=reason[si,FD]==0
        b=reason[si,C0]==0
        joint=a&b
        p[si]=(joint[:,:25].sum(axis=1)>0)&(joint[:,25:].sum(axis=1)>0)
        chk=support[support.source.eq(src)]
        ids=keys.get_indexer(chk.event_id)
        assert len(chk)==p[si].sum() and p[si,ids].all()
        rows=refs[refs.source.eq(src)]
        id2=keys.get_indexer(rows.event_id)
        col2=pd.Index(REL).get_indexer(rows.relative_day)
        assert (id2>=0).all() and (col2>=0).all()
        assert len(rows)==(joint&p[si,:,None]).sum() and joint[id2,col2].all() and p[si,id2].all()
        for side,col in enumerate(["physical_date_FD","physical_date_C0"]):
            assert np.array_equal(dates[side,id2,col2],days(rows[col]))
        audit.append(dict(check="REBUILT_FULL_CALENDAR_PRIMARY_COMMON_DATES",source=src,status="PASS",
                          n_event_platforms=len(chk),n_joint_date_refs=len(rows)))
    np.savez_compressed(OUT/"A3_RANK1_CALENDAR_SUPPORT_MASKS.npz",dates=dates,reason=reason,primary=p)
    columns=["event_id","eid","site_id","year","block_200km"]
    parquet("A3_RANK1_CALENDAR_EVENT_KEYS.parquet",ev[columns])
    save("A3_DAILY_SUPPORT_SOURCE_REFERENCES.csv",qaudit)
    save("A3_DAILY_SUPPORT_QC.csv",audit)
    wx,waudit=weather(dates,ev)
    save("A3_DAILY_ERA_COVERAGE.csv",waudit)
    # Store each requested site/UTC date once, even when both arms reuse it.
    site_day=(dates.astype(np.int64)*len(sites)+loc[None,:,None]).ravel()
    key,first=np.unique(site_day,return_index=True)
    day,site=np.divmod(key,len(sites))
    unique=pd.DataFrame(wx.reshape(-1,len(FIELDS))[first],columns=FIELDS)
    unique.insert(0,"site_day_key",key)
    unique.insert(1,"site_id",sites.take(site))
    unique.insert(2,"daily_UTC_label_matched_to_physical_date",date_at(day))
    parquet("A3_RANK1_CALENDAR_ERA_LOOKUP.parquet",unique)
    print("Daily support and weather windows complete",flush=True)


if __name__=="__main__":
    main()

