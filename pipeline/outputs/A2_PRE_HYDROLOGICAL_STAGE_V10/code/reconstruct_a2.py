"""A2.0 baseline gate, A2.1 calendar/daily inputs, and A2.3 common platform supports."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import numpy as np
import pandas as pd

from core_a2 import (OUT,V48,V49,REL,PRE,POST,PLATFORMS,MINIMUM,EPS,frozen,maps,
                     extract_stream,load_rzsm,save,parquet,days,date_at)

COMPONENTS={"E1":["FD_day"],"E2":["FD_day","C0_day"],"E3":["FD_day","FD_night"]}
REFERENCE={"E1":("V48_MAIN_EFFECT_ESTIMATES.csv",_fd_config.expected("primary_e1_events")),
           "E2":("V49_E2_MAIN_RESULTS.csv",_fd_config.expected("primary_e2_events")),
           "E3":("V48_MAIN_EFFECT_ESTIMATES.csv",_fd_config.expected("primary_e3_events"))}
REL_COL=pd.Index(REL)


def mean(data,mask):
    n=mask.sum(axis=1)
    s=np.where(mask,data,0).sum(axis=1,dtype=float)
    return np.divide(s,n,out=np.full(len(n),np.nan),where=n>0)


def endpoint_pre(parts,mask,endpoint):
    if endpoint=="E1":
        return mean(parts[0],mask)
    if endpoint=="E2":
        return mean(parts[0],mask)-mean(parts[1],mask)
    return mean(parts[1]-parts[0],mask)


def original_effect(pre,post,parts,pre_mask,post_mask,endpoint):
    if endpoint=="E2":
        fd=mean(parts[0],post_mask)-mean(parts[0],pre_mask)
        c0=mean(parts[1],post_mask)-mean(parts[1],pre_mask)
        return fd-c0
    return post-pre


def validate_effect(q,src,endpoint,ev,eligible,pre,post,value,checks):
    ids=ev.event_id
    if endpoint in ("E1","E3"):
        official=pd.read_parquet(V48/f"V48_{endpoint}_EVENT_LEVEL.parquet",
                                 filters=[("source","=",src),("phase","=","POST4_10"),("variant","=","MAIN_PHYSICAL_DAY")])
        official=official[["event_id","site_id","value","n_pre","n_post","pre_mean","post_mean"]]
    else:
        official=pd.read_parquet(V49/"V49_SATELLITE_EVENT_EFFECTS.parquet",
                                 filters=[("source","=",src),("endpoint","=","E2"),("analysis","=","MAIN_COMMON_MIN1")])
        official=official.rename(columns={"n_common_pre":"n_pre","n_common_post":"n_post"})
        official["pre_mean"]=official.event_pre_mean-official.control_pre_mean
        official["post_mean"]=official.event_post_mean-official.control_post_mean
        official=official[["event_id","site_id","value","n_pre","n_post","pre_mean","post_mean"]]
    aligned=official.set_index("event_id").reindex(ids)
    assert not official.event_id.duplicated().any()
    assert aligned.value.notna().to_numpy().tolist()==eligible.tolist(),(src,endpoint,"support differs")
    assert aligned.site_id[eligible].to_numpy().tolist()==ev.site_id[eligible].to_numpy().tolist()
    for f,o in (("n_pre",pre.sum(axis=1)),("n_post",post.sum(axis=1))):
        assert np.array_equal(aligned.loc[eligible,f].to_numpy(),o[eligible])
        if endpoint=="E2": assert np.array_equal(aligned.loc[ev.control_id.notna().to_numpy(),f].to_numpy(),o[ev.control_id.notna()])
        else: assert np.array_equal(aligned[f].to_numpy(),o)
    errors={}
    for field,estim in (("pre_mean",q[0]),("post_mean",q[1]),("value",value)):
        err=float(np.max(np.abs(aligned.loc[eligible,field].to_numpy()-estim[eligible])))
        assert err<EPS,(src,endpoint,field,err)
        errors[field+"_max_abs_error"]=err
    checks.append(dict(check="V48_V49_PLATFORM_ENDPOINT",endpoint=endpoint,source=src,n_event_platform=int(eligible.sum()),
                       status="PASS",**errors))


def id_and_day(ev,rows):
    eid=pd.Index(ev.event_id).get_indexer(rows.event_id)
    col=REL_COL.get_indexer(rows.relative_day)
    assert (eid>=0).all() and (col>=0).all()
    assert np.array_equal(ev.site_id.to_numpy()[eid],rows.site_id.to_numpy())
    assert not rows.duplicated(["event_id","relative_day"]).any()
    return eid,col


def validate_refs(ev,src,endpoint,valid,eligible,dates,dates_c0,parts,checks):
    if endpoint=="E1":
        return
    if endpoint=="E3":
        paths=sorted((V48/"event_chunks").glob(f"*/{src}_ACTUAL_PHYSICAL_PAIRS.parquet"))
        assert len(paths)==24
        chunks=[]
        for p in paths:
            rows=pd.read_parquet(p)
            if len(rows):  # The frozen pre-Aqua 2001 partition has no rows and a null schema.
                chunks.append(rows[rows.phase.isin(["PRE30_6","POST4_10"])])
        ref=pd.concat(chunks,ignore_index=True)
        assert ref.source.eq(src).all()
        ei,ri=id_and_day(ev,ref)
        assert np.array_equal(days(ref.physical_date),dates[ei,ri])
        assert np.array_equal(days(ref.day_source_date),dates[ei,ri])
        assert np.array_equal(days(ref.night_source_date),dates[ei,ri]-int(src=="AQUA"))
        assert len(ref)==int(valid.sum()) and valid[ei,ri].all()
        for k,z in zip(("day_anomaly_C","night_anomaly_C"),parts):
            assert np.array_equal(ref[k].to_numpy(),z[ei,ri])
        assert np.array_equal(ref.D_C.to_numpy(),(parts[1]-parts[0])[ei,ri])
        checks.append(dict(check="V48_ACTUAL_E3_MATCHED_DAY_KEYS_ALL_PAIRS",endpoint=endpoint,source=src,n_date_refs=len(ref),status="PASS"))
    else:
        p=V49/f"event_chunks/{src}/ACTUAL_COMMON_DATE_REFERENCES.parquet"
        ref=pd.read_parquet(p)
        assert ref.source.eq(src).all() and set(ref.role)=={"EVENT","C0"}
        for role,d in (("EVENT",dates),("C0",dates_c0)):
            rows=ref[ref.role.eq(role)]
            ei,ri=id_and_day(ev,rows)
            assert np.array_equal(days(rows.physical_date),d[ei,ri])
            assert len(rows)==int((valid&eligible[:,None]).sum()) and (eligible[ei]&valid[ei,ri]).all()
            for k,z in zip(("event_anomaly_C","control_anomaly_C"),parts):
                assert np.array_equal(rows[k].to_numpy(),z[ei,ri])
            checks.append(dict(check="V49_ACTUAL_COMMON_DATE_"+role,endpoint=endpoint,source=src,n_date_refs=len(rows),status="PASS"))


def attrs(ev):
    return ev[["eid","event_id","site_id","block_200km","year","lag_group","lag_days","dry_onset","t0","tSM",
               "tSM_month","t0_month","dry_onset_month","lon","lat","lc_igbp_mode","lc_valid_fraction",
               "decline_pct_per_pentad","low_percentile","duration_sustained_exit_pentads",
               "event_min_rzsm_SUST_spell_m3m3","pilot_group"]]


def main():
    ev=frozen()
    dates,dates_c0,stage=maps(ev)
    checks=[]
    inputs=[]
    data={}
    baseline={}
    for src in PLATFORMS:
        (day,c0),(raw_day,raw_c0),d=extract_stream(src,"day",ev,dates,dates_c0)
        (night,),(raw_night,),n=extract_stream(src,"night",ev,dates,dates_c0)
        inputs.extend(d+n)
        data[src]=dict(FD_day=(day.astype(float),raw_day),FD_night=(night.astype(float),raw_night),
                       C0_day=(c0.astype(float),raw_c0))
        print("actual observation partitions loaded",src,flush=True)
        for endpoint,names in COMPONENTS.items():
            parts=[data[src][k][0] for k in names]
            finite=np.logical_and.reduce([np.isfinite(p) for p in parts])
            pre_mask,post_mask=finite&PRE,finite&POST
            elig=(pre_mask.sum(axis=1)>=MINIMUM[endpoint])&(post_mask.sum(axis=1)>=MINIMUM[endpoint])
            pre,post=endpoint_pre(parts,pre_mask,endpoint),endpoint_pre(parts,post_mask,endpoint)
            value=original_effect(pre,post,parts,pre_mask,post_mask,endpoint)
            validate_effect((pre,post),src,endpoint,ev,elig,pre_mask,post_mask,value,checks)
            validate_refs(ev,src,endpoint,finite,elig,dates,dates_c0,parts,checks)
            baseline[(endpoint,src)]=(parts,pre_mask,post_mask,pre,post,value,elig)
    for endpoint,(filename,expected_n) in REFERENCE.items():
        runs=[pd.Series(np.where(baseline[(endpoint,s)][-1],baseline[(endpoint,s)][-2],np.nan))
              for s in PLATFORMS]
        equal=pd.concat(runs,axis=1).mean(axis=1).dropna()
        if endpoint=="E2":
            off=pd.read_csv(V49/filename).query("endpoint=='E2' and analysis=='MAIN_COMMON_MIN1'").iloc[0]
        else:
            off=pd.read_csv(V48/filename).query("endpoint==@endpoint and phase=='POST4_10'").iloc[0]
        assert len(equal)==int(off.n_events)==expected_n
        err=abs(equal.mean()-off.estimate)
        assert err<EPS
        checks.append(dict(check="FORMAL_POST1_REPRODUCTION",endpoint=endpoint,n_events=len(equal),
                           actual=equal.mean(),frozen=off.estimate,value_max_abs_error=err,status="PASS"))
    save("A2_ACCEPTANCE_QC.csv",checks)
    save("A2_FROZEN_ANOMALY_PARTITION_REFERENCES.csv",inputs)
    print("A2.0 gate passed; now calculating new hydrological sensitivity",flush=True)
    rz,rzkey,rz_c0,rzkey_c0=load_rzsm(ev,dates,dates_c0)
    process_sensitivity(ev,dates,dates_c0,stage,rz,rzkey,rz_c0,rzkey_c0,data,baseline,checks)


def process_sensitivity(ev,dates,dates_c0,stage,rz,rzkey,rz_c0,rzkey_c0,data,baseline,checks):
    n_cal=np.column_stack([(stage==k).sum(axis=1) for k in range(3)])
    restrict=stage==1
    bits=np.left_shift(np.uint32(1),np.arange(len(REL),dtype=np.uint32))
    e=attrs(ev).copy()
    for i in range(3):
        e[f"calendar_P{i}"]=n_cal[:,i]
    e["calendar_stage_mask"]=np.sum((n_cal>0)*np.array([1,2,4]),axis=1)
    assert e[[f"calendar_P{k}" for k in range(3)]].sum(axis=1).eq(25).all()
    parquet("A2_EVENT_CALENDAR_STAGE_COUNTS.parquet",e)
    ii,jj=np.where(np.broadcast_to(PRE,dates.shape))
    parquet("A2_PRE_CALENDAR_RZSM_DAY_LINKS.parquet",
            pd.DataFrame(dict(eid=ii.astype(np.int32),relative_day=REL[jj].astype(np.int8),
                              physical_date=date_at(dates[ii,jj]),stage=stage[ii,jj],
                              pentad_ref=rzkey[ii,jj],RZSM_pct=rz[ii,jj])))
    frames=[]
    refs=[]
    for (endpoint,src),(parts,pre_mask,post_mask,pre,post,value,elig) in baseline.items():
        nmes=COMPONENTS[endpoint]
        sub=attrs(ev[elig]).assign(endpoint=endpoint,source=src)
        rest=pre_mask&restrict
        nrest=rest.sum(axis=1)
        keep=nrest>=MINIMUM[endpoint]
        np0,nq0=pre_mask.sum(axis=1),post_mask.sum(axis=1)
        sub["m1_eligible"]=keep[elig]
        sub["pre_days"]=np0[elig]
        sub["post_days"]=nq0[elig]
        sub["restricted_pre_days"]=nrest[elig]
        sub["calendar_restricted_days"]=n_cal[elig,1]
        for k in range(3):
            sub[f"n_P{k}"]=(pre_mask&(stage==k)).sum(axis=1)[elig]
            sub[f"calendar_P{k}"]=n_cal[elig,k]
        sub["pre_date_mask"]=np.sum(bits*pre_mask[elig],axis=1,dtype=np.uint32)
        sub["restricted_pre_date_mask"]=np.sum(bits*rest[elig],axis=1,dtype=np.uint32)
        sub["post_date_mask"]=np.sum(bits*post_mask[elig],axis=1,dtype=np.uint32)
        sub["PRE"]=pre[elig]
        sub["POST1"]=post[elig]
        sub["M0"]=value[elig]
        sub["M1"]=np.where(keep,value,np.nan)[elig]
        rp=endpoint_pre(parts,rest,endpoint)
        sub["restricted_PRE"]=rp[elig]
        restricted_effect=original_effect(rp,post,parts,rest,post_mask,endpoint)
        sub["M2"]=np.where(keep,restricted_effect,np.nan)[elig]
        for k,arr in zip(nmes,parts):
            raw=data[src][k][1]
            sub[f"{k}_restricted_raw_QA50"]=(raw&restrict).sum(axis=1)[elig]
            sub[f"{k}_restricted_anomaly_days"]=(np.isfinite(arr)&restrict).sum(axis=1)[elig]
            sub[f"{k}_PRE"]=mean(arr,pre_mask)[elig]
            sub[f"{k}_POST1"]=mean(arr,post_mask)[elig]
            sub[f"{k}_change"]=sub[f"{k}_POST1"]-sub[f"{k}_PRE"]
            sub[f"{k}_restricted_PRE"]=mean(arr,rest)[elig]
            sub[f"{k}_restricted_change"]=sub[f"{k}_POST1"]-sub[f"{k}_restricted_PRE"]
        if endpoint=="E2":
            sub["control_id"]=ev.control_id[elig]
            sub["control_anchor"]=ev.control_anchor[elig]
        fraw=sub.FD_day_restricted_raw_QA50
        fobs=sub.FD_day_restricted_anomaly_days
        tkey=nmes[-1]
        sraw=sub[f"{tkey}_restricted_raw_QA50"]
        sobs=sub[f"{tkey}_restricted_anomaly_days"]
        any_cal=sub.calendar_restricted_days.gt(0)
        sub["flag_no_restricted_calendar"]=~any_cal
        sub["flag_FD_day_no_raw_QA50"]=any_cal&fraw.eq(0)
        sub["flag_FD_day_no_anomaly"]=any_cal&fobs.eq(0)
        for other in ("FD_night","C0_day"):
            sub[f"flag_{other}_no_raw_QA50"]=any_cal&sraw.eq(0) if other==tkey else False
            sub[f"flag_{other}_no_anomaly"]=any_cal&sobs.eq(0) if other==tkey else False
        sub["flag_no_E2_common_days"]=any_cal&sub.restricted_pre_days.eq(0) if endpoint=="E2" else False
        sub["flag_no_E3_paired_days"]=any_cal&sub.restricted_pre_days.eq(0) if endpoint=="E3" else False
        sub["flag_positive_below_minimum"]=sub.restricted_pre_days.between(1,MINIMUM[endpoint]-1)
        sub["main_EP_disposition"]=np.select(
            [sub.m1_eligible,~any_cal,fraw.eq(0),fobs.eq(0),sraw.eq(0),sobs.eq(0),sub.flag_positive_below_minimum],
            ["RETAINED","NO_RESTRICTED_CALENDAR","FD_DAY_NO_RAW_QA50","FD_DAY_NO_VALID_ANOMALY",
             tkey.upper()+"_NO_RAW_QA50",tkey.upper()+"_NO_VALID_ANOMALY","BELOW_FORMAL_MINIMUM"],
            default={"E1":"OTHER","E2":"NO_SYNCHRONOUS_FD_C0_DATE","E3":"NO_SAME_PHYSICAL_DAY_PAIR"}[endpoint])
        assert not sub.main_EP_disposition.eq("OTHER").any()
        q=sub[sub.m1_eligible]
        rhs=q.PRE-q.restricted_PRE
        delta=q.M2-q.M1
        if endpoint=="E2":
            double=(q.FD_day_PRE-q.FD_day_restricted_PRE)-(q.C0_day_PRE-q.C0_day_restricted_PRE)
            assert np.max(abs(delta-double))<EPS
        elif endpoint=="E3":
            paired=(q.FD_night_PRE-q.FD_night_restricted_PRE)-(q.FD_day_PRE-q.FD_day_restricted_PRE)
            assert np.max(abs(delta-paired))<EPS
        err=float(np.max(abs(delta-rhs)))
        assert err<EPS and np.array_equal(q.post_date_mask.to_numpy(),sub.loc[sub.m1_eligible,"post_date_mask"])
        checks.append(dict(check="FIXED_POST1_AND_COMPONENT_LINEAR_IDENTITY",endpoint=endpoint,source=src,
                           n_event_platform=len(q),value_max_abs_error=err,status="PASS"))
        frames.append(sub)
        i,j=np.where(elig[:,None]&(pre_mask|post_mask))
        detail=pd.DataFrame(dict(eid=i.astype(np.int32),endpoint=endpoint,source=src,relative_day=REL[j].astype(np.int8),
                                 FD_physical_date=date_at(dates[i,j]),stage=stage[i,j],
                                 FD_pentad_ref=rzkey[i,j],FD_RZSM_pct=rz[i,j],restricted_P1=restrict[i,j],
                                 C0_physical_date=date_at(dates_c0[i,j]) if endpoint=="E2" else pd.NaT,
                                 C0_pentad_ref=rzkey_c0[i,j] if endpoint=="E2" else np.int16(-1),
                                 C0_RZSM_pct=rz_c0[i,j] if endpoint=="E2" else np.float32(np.nan)))
        for k,arr in zip(nmes,parts):
            detail[k+"_anomaly_C"]=arr[i,j].astype(np.float32)
        refs.append(detail)
    parquet("A2_EVENT_PLATFORM_RESTRICTED_PRE.parquet",pd.concat(frames,ignore_index=True))
    parquet("A2_EVENT_PLATFORM_OBSERVED_DATES.parquet",pd.concat(refs,ignore_index=True))
    save("A2_ACCEPTANCE_QC.csv",checks)


if __name__=="__main__":
    main()

