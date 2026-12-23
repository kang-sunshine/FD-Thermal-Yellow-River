"""Reconstruct frozen platform E3 and date support before A4 sensitivity."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parent
S1=ROOT/"FD_PAPER_SUPP_S1"
A2=ROOT/"A2_PRE_HYDROLOGICAL_STAGE_V10"
sys.path.insert(0,str(ROOT/"A3_MIN3_COMMON_SUPPORT_V10/code"))
from core_a3 import V47,V48,V49,PHASE,PLATFORMS,EPS,SEED,B,BLOCK,draws,counts,ci,sha

LOCK=OUT/"A4_DESIGN_LOCK.json"
WINDOWS=("PRE","POST1")
PERIODS=("day","night")
PHASE_NAMES={"PRE30_6":"PRE","POST4_10":"POST1"}
MARGINAL=["PRE_TERRA","POST1_TERRA","PRE_AQUA","POST1_AQUA"]
P0="P0"; P1="P1"; P2="P2"
STUDIES=(P0,P1,P2,"P3_MIN2","P3_MIN3")


def save(name,frame):
    pd.DataFrame(frame).to_csv(OUT/name,index=False,encoding="utf-8-sig")


def parquet(name,frame):
    frame.to_parquet(OUT/name,index=False,compression="zstd")


def read(name):
    return pd.read_parquet(OUT/name) if name.endswith(".parquet") else pd.read_csv(OUT/name)


def resampling():
    with np.load(S1/"bootstrap/D_AQUA_MINUS_TERRA_E3.npz") as a:
        ids,ix=a["block_ids"],a["indices"]
    assert (len(ids),ix.shape)==(41,(1000,41))
    assert np.array_equal(np.random.default_rng(SEED).integers(0,len(ids),ix.shape),ix)
    return pd.Index(ids),counts(ix,len(ids))


def limits():
    p=json.loads(LOCK.read_text())
    assert p["phase_definition"]["PRE"]==[-30,-6] and p["phase_definition"]["POST1"]==[4,10]
    q=p["strict_sensitivity_minima_both_windows"]
    assert q==[2,3]
    return q


def pair_records(src,p0):
    model=pd.Index(p0.event_id)
    fields=["event_id","site_id","source","phase","physical_date","day_source_date",
            "night_source_date","relative_day","day_anomaly_C","night_anomaly_C","D_C"]
    chunks=[]
    for path in sorted((V48/"event_chunks").glob(f"*/{src}_ACTUAL_PHYSICAL_PAIRS.parquet")):
        z=pd.read_parquet(path,columns=fields)
        z=z[z.event_id.isin(model)&z.phase.isin(PHASE_NAMES)].copy()
        if len(z):
            chunks.append(z)
    a=pd.concat(chunks,ignore_index=True)
    assert a.source.eq(src).all() and not a.duplicated(["event_id","physical_date"]).any()
    assert a.D_C.eq(a.night_anomaly_C-a.day_anomaly_C).all()
    assert a[["day_anomaly_C","night_anomaly_C"]].notna().all().all()
    a["window"]=a.phase.map(PHASE_NAMES)
    assert a.relative_day[a.window.eq("PRE")].between(-30,-6).all()
    assert a.relative_day[a.window.eq("POST1")].between(4,10).all()
    rec=p0.set_index("event_id").reindex(a.event_id)
    assert a.site_id.to_numpy().tolist()==rec.site_id.to_numpy().tolist()
    assert (a.physical_date.to_numpy()==(rec.tSM.to_numpy()+pd.to_timedelta(a.relative_day,unit="D").to_numpy())).all()
    assert a.day_source_date.eq(a.physical_date).all()
    assert a.night_source_date.eq(a.physical_date-pd.Timedelta(days=int(src=="AQUA"))).all()
    k=["event_id","site_id","physical_date","relative_day","window"]
    return a[k+[f for f in fields if f not in k+["phase","source"]]].rename(columns={
        f:f+"_"+src for f in a if f not in k})


def metric_table(daily,base,common_only):
    support=daily[daily.common_four_streams] if common_only else daily
    value={}
    for src in PLATFORMS:
        a=support.dropna(subset=["D_C_"+src])
        groups=a.groupby(["event_id","window"],sort=True)
        for column,output in (("day_anomaly_C","day"),("night_anomaly_C","night"),("D_C","D")):
            tab=groups[column+"_"+src].mean().unstack().reindex(base.event_id)
            for w in WINDOWS:
                value[f"{src}_{output}_{w}"]=tab[w].to_numpy()
            value[f"{src}_{output}_change"]=tab.POST1.to_numpy()-tab.PRE.to_numpy()
        value[src+"_E3"]=value.pop(src+"_D_change")
    e=base.assign(**value)
    for arm in ["day","night","D"]:
        for tt in [*WINDOWS,"change"]:
            if arm=="D" and tt=="change":
                continue
            e[f"G_{arm}_{tt}"]=e[f"AQUA_{arm}_{tt}"]-e[f"TERRA_{arm}_{tt}"]
    e["G_E3"]=e.AQUA_E3-e.TERRA_E3
    can=e.G_E3.notna()
    assert np.max(np.abs((e.G_E3-(e.G_night_change-e.G_day_change))[can]))<EPS
    assert np.max(np.abs((e.G_E3-(e.G_D_POST1-e.G_D_PRE))[can]))<EPS
    for src in PLATFORMS:
        assert np.max(abs((e[src+"_E3"]-(e[src+"_night_change"]-e[src+"_day_change"]))[can]))<EPS
    return e


def date_stats(daily,p0):
    e=p0[["event_id","site_id","year",BLOCK]].copy()
    s=daily.copy()
    epoch=np.where(s.relative_day.lt(0),s.relative_day+30,s.relative_day+21)
    s["bit"]=np.left_shift(np.uint64(1),epoch.astype(np.uint64))
    for src in PLATFORMS:
        real=s[s["D_C_"+src].notna()]
        z=real.groupby("event_id").bit.sum()
        e["signature_"+src]=e.event_id.map(z).astype(np.uint64)
    tables=[]
    for window in WINDOWS:
        g=s[s.window.eq(window)].assign(TERRA=lambda x:x.D_C_TERRA.notna(),AQUA=lambda x:x.D_C_AQUA.notna())
        group=g.groupby("event_id").agg(Terra_dates=("TERRA","sum"),Aqua_dates=("AQUA","sum"),
            common_dates=("common_four_streams","sum"),union_dates=("relative_day","size")).reset_index()
        group=group.merge(e,on="event_id",validate="one_to_one")
        terra,aqua,both,union=[group[k] for k in ("Terra_dates","Aqua_dates","common_dates","union_dates")]
        assert terra.gt(0).all() and aqua.gt(0).all() and np.array_equal(terra+aqua-both,union)
        group["Terra_only_dates"]=terra-both
        group["Aqua_only_dates"]=aqua-both
        group["Jaccard"]=both/union
        group["equal_window_sets"]=both.eq(union)
        group["window"]=window
        tables.append(group)
    z=pd.concat(tables,ignore_index=True)
    inter=z.pivot(index="event_id",columns="window",values="common_dates").reindex(e.event_id)
    equal=z.groupby("event_id").equal_window_sets.all().reindex(e.event_id)
    e["both_windows_equal"]=equal.to_numpy()
    assert e.both_windows_equal.eq(e.signature_TERRA.eq(e.signature_AQUA)).all()
    for w in WINDOWS:
        e["common_"+w]=inter[w].to_numpy()
    for k in [1,*limits()]:
        e[f"MIN{k}"]=e.common_PRE.ge(k)&e.common_POST1.ge(k)
    z=z.merge(e[["event_id","both_windows_equal","MIN1","MIN2","MIN3"]],on="event_id",validate="many_to_one")
    return e,z


def preflight(own,w,valid,states):
    old=pd.read_parquet(S1/"S1_D_TerraAqua_CommonSupport.parquet").set_index("event_id").sort_index()
    now=w.set_index("event_id").sort_index()
    assert now.index.equals(old.index)
    assert now.both_windows_equal.eq(old.identical_physical_pair_date_sets).all() and now.both_windows_equal.sum()==74
    for src in PLATFORMS:
        assert now["signature_"+src].eq(old["date_signature_"+src]).all()
        d=states.pivot(index="event_id",columns="window",values=f"{src.title()}_dates").reindex(old.index)
        for w1,w2 in [("PRE","pre"),("POST1","post")]:
            assert d[w1].eq(old[f"n_{w2}_{src}"]).all()
    for nowfield,oldfield in [("common_PRE","n_intersection_PRE"),("common_POST1","n_intersection_POST")]:
        assert now[nowfield].eq(old[oldfield]).all()
    official=pd.read_csv(S1/"S1_D_TerraAqua_Comparison.csv").set_index("contrast")
    t2=pd.read_csv(ROOT/"JAG_SUPPLEMENTARY_FINAL/tables/Table_S2.csv").set_index("contrast")
    ids,weight=resampling()
    pairs={"G_E3":"AQUA_MINUS_TERRA_E3","G_day_change":"AQUA_MINUS_TERRA_PAIRED_DAY",
           "G_night_change":"AQUA_MINUS_TERRA_PAIRED_NIGHT"}
    for src in PLATFORMS:
        pairs.update({src+"_E3":f"COMMON_{src}_E3",src+"_day_change":f"COMMON_{src}_DAY",
                      src+"_night_change":f"COMMON_{src}_NIGHT"})
    q=own.set_index("event_id").sort_index()
    checks=[]
    for field,ref in pairs.items():
        archives=official.loc[ref]
        assert len(q)==archives.n_events and q.site_id.nunique()==archives.n_sites and q[BLOCK].nunique()==archives.n_blocks
        bootstrap=draws(q,field,ids,weight)
        report=dict(estimate=q[field].mean(),**ci(bootstrap,q[BLOCK].nunique()))
        with np.load(S1/f"bootstrap/D_{ref}.npz") as n:
            assert np.array_equal(n["block_ids"],ids.to_numpy())
            residual=float(np.max(np.abs(n["estimates"]-bootstrap)))
        assert residual<EPS
        maximum=max(abs(report["estimate"]-archives["mean"]),abs(report["ci_low"]-archives.ci_low),
                    abs(report["ci_high"]-archives.ci_high))
        assert maximum<EPS and abs(t2.loc[ref,"mean"]-archives["mean"])<EPS
        checks.append(dict(metric=field,archive_source=ref,n_events=len(q),n_sites=q.site_id.nunique(),
                           n_blocks=q[BLOCK].nunique(),max_abs_draw_error=residual,max_abs_summary_error=maximum,
                           identical_both_date_sets=int(now.both_windows_equal.sum()),**report))
    all_v=valid.set_index(["event_id","source"])
    for src in PLATFORMS:
        branch=all_v.xs(src,level="source").loc[q.index]
        for actual,target in [(src+"_E3","value"),(src+"_day_change","paired_day_change"),
                              (src+"_night_change","paired_night_change")]:
            assert np.max(np.abs(q[actual]-branch[target]))<EPS
    return checks


def main():
    limits()
    ev=pd.read_parquet(A2/"A2_EVENT_CALENDAR_STAGE_COUNTS.parquet")
    assert len(ev)==_fd_config.expected("selected_events") and ev.event_id.is_unique
    table=pd.read_parquet(V48/"V48_E3_EVENT_LEVEL.parquet",filters=[
        ("phase","=","POST4_10"),("variant","=","MAIN_PHYSICAL_DAY"),("source","in",list(PLATFORMS))])
    assert not table.duplicated(["event_id","source"]).any()
    assert table.value.notna().eq(table.n_pre.gt(0)&table.n_post.gt(0)).all()
    valid=table[table.value.notna()]
    num=valid.groupby("event_id").source.nunique()
    p0=ev[ev.event_id.isin(num[num.eq(2)].index)].drop(
        columns=["calendar_P0","calendar_P1","calendar_P2","calendar_stage_mask"]).copy()
    assert len(p0)==_fd_config.expected("both_satellites_events")
    t,a=[pair_records(src,p0) for src in PLATFORMS]
    merged=t.merge(a,on=["event_id","site_id","physical_date","relative_day","window"],how="outer",validate="one_to_one")
    merged["common_four_streams"]=merged.D_C_TERRA.notna()&merged.D_C_AQUA.notna()
    support,detail=date_stats(merged,p0)
    own=metric_table(merged,p0,False)
    ready=preflight(own,support,valid,detail)
    save("A4_BASELINE_REPRODUCTION.csv",ready)
    parquet("A4_P0_ORIGINAL_EVENT_COMPONENTS.parquet",own)
    parquet("A4_P0_PAIRED_DATE_UNION.parquet",merged)
    parquet("A4_EVENT_DATE_SUPPORT.parquet",detail)
    parquet("A4_COMMON_EVENT_MEMBERSHIP.parquet",support)
    parquet("A4_OFFICIAL_E3_PLATFORM_SUPPORT_COUNTS.parquet",table[["event_id","source","n_pre","n_post","value"]])
    save("A4_ACCEPTANCE_QC.csv",[
      dict(check="FROZEN_E3_PLATFORM_SUPPORT_MIN1",status="PASS",n=len(table)),
      dict(check="S1_BASELINE_POINT_INTERVAL_AND_ALL_DRAWS",status="PASS",n=len(ready)),
      dict(check="S1_FULL_PHASE_BITSETS_AND_INTERSECTION_COUNTS",status="PASS",n=len(support)),
      dict(check="AQUA_NIGHT_SOURCE_PHYSICAL_OFFSET_AND_OTHER_DAY_ALIGNMENT",status="PASS",n=len(merged)),
      dict(check="LOCKED_DESIGN_SHA256_BEFORE_NEW_EFFECTS",status="PASS",detail=sha(LOCK))])
    print("A4.0 frozen baseline reproduced; 74 identical full PRE/POST1 sets; intersections:",support[["MIN1","MIN2","MIN3"]].sum().to_dict(),flush=True)


if __name__=="__main__":
    main()

