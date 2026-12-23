# -*- coding: utf-8 -*-
"""Local-only exact demand sizing after real full-basin inventory. No GEE tasks.

Frozen V39 C0 calendar matching, V310 primary rank1; V38 source dates/baseline.
Writes source keys per site compressed, then source/year/month summary. No LST
or QA/observed temperature values are read. BLIND12 sites excluded entirely.
"""
from pathlib import Path
import json,hashlib,sys
from functools import lru_cache
import pandas as pd,numpy as np
OUT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(OUT))
from V42_RUN_FULL_BASIN import sha,jwrite,stamp
PHASES=[(-30,-6),(4,10),(11,30),(31,60)]

@lru_cache(maxsize=None)
def designs(anchor):
    out=[]
    for source in ['TERRA','AQUA']:
        for period in ['day','night']:
            offset=int(source=='AQUA' and period=='night')
            for lo,hi in PHASES:
                d=pd.Timestamp(anchor)+pd.to_timedelta(np.arange(lo,hi+1)-offset,unit='D')
                ok=(d.year>=2001)&(d.year<=2024)&(d.month>=3)&(d.month<=10)
                if source=='AQUA':ok&=d>=pd.Timestamp('2002-07-04')
                out.append(int(ok.sum()))
    return np.asarray(out)

def main():
    state=OUT/'V42_ACTUAL_EVENT_INVENTORY_STATUS.json'
    if not state.exists():raise RuntimeError('PENDING real full-basin events. No extrapolation from96 pilot cells.')
    status=json.loads(state.read_text(encoding='utf-8'))
    if status['pilot96_consistency_gate']!='PASS':raise RuntimeError('Resolve full-export migration discrepancy before LST demand planning.')
    dest=OUT/'ACTUAL_MODIS_DEMAND';dest.mkdir(exist_ok=True)
    token=sha(state);done=dest/'COMPLETE.json'
    if done.exists():raise RuntimeError('Exact LST demand already frozen; preserve it.')
    grid=pd.read_csv(OUT/'V42_FULL_BASIN_GRID_MANIFEST.csv');sealed=set(grid.loc[grid.pilot_group.eq('BLIND12'),'site_id'])
    ev=pd.read_csv(OUT/'V42_FULL_BASIN_EVENTS.csv');target=ev[ev.priority_for_thermal&~ev.site_id.isin(sealed)].copy()
    days=pd.date_range('2001-01-01','2024-12-31');day_year=days.year.to_numpy();day_month=days.month.to_numpy();date_strings=days.strftime('%Y-%m-%d');dn=days.dayofyear.to_numpy()-(days.is_leap_year&(day_month>2)).astype(int)
    events_by_site={site:a for site,a in ev.groupby('site_id')}
    keysdir=dest/'source_keys';keysdir.mkdir(exist_ok=True);matchrows=[];support=[];size=[];windows=[];baseline_rules=[]
    tolerance=np.tile([3,2,2,3],4)
    for chunk in sorted((OUT/'processed/event_chunks').glob('chunk*')):
        score=pd.read_parquet(chunk/'scores.parquet')
        for site,t in target[target.site_id.isin(score.site_id)].groupby('site_id'):
            assert site not in sealed
            s=score[score.site_id.eq(site)].sort_values(['year','pentad']).copy();s['date']=pd.to_datetime(s.pentad_start);s['doy']=s.date.dt.dayofyear-(s.date.dt.is_leap_year&(s.date.dt.month>2)).astype(int)
            valid=np.ones(len(s),bool)
            for r in events_by_site[site].itertuples():
                start=pd.Timestamp(r.rapid_start);end=pd.Timestamp(r.tSM_sustained_ge40) if pd.notna(r.tSM_sustained_ge40) else pd.Timestamp(r.t0_first_ge20);end+=pd.Timedelta(days=60)
                valid&=~((s.date-pd.Timedelta(days=30)<=end)&(s.date+pd.Timedelta(days=60)>=start)).to_numpy()
            candidates=s[valid].copy();calendar={};anchors=[]
            for r in t.itertuples():
                anchor=pd.Timestamp(r.tSM_sustained_ge40);doy=anchor.dayofyear-int(anchor.is_leap_year and anchor.month>2);a=candidates.copy();gap=abs(a.doy-doy);a['seasonal_gap_days']=np.minimum(gap,365-gap);a['year_gap']=abs(a.year-r.year)
                a=a[(a.year_gap>0)&(a.year_gap<=5)&a.seasonal_gap_days.le(15)].copy();n_season=len(a)
                if len(a):
                    da=designs(anchor);diff=np.vstack([abs(calendar.setdefault(d,designs(d))-da) for d in a.date]);a['calendar_compatible']=(diff<=tolerance).all(axis=1);a['calendar_distance']=((diff/tolerance)**2).mean(axis=1);a=a[a.calendar_compatible].copy()
                else:a['calendar_distance']=pd.Series(dtype=float)
                a['distance']=(a.seasonal_gap_days/15)**2+(a.year_gap/5)**2+a.calendar_distance;a=a.sort_values(['distance','year','date']).drop_duplicates('year').head(3)
                support.append(dict(event_id=r.event_id,site_id=site,n_season_year_candidates=n_season,n_frozen_C0_candidates=len(a),status='MATCHED' if len(a) else 'NO_COMMON_CALENDAR_BACKGROUND'))
                for rank,z in enumerate(a.itertuples(),1):
                    matchrows.append(dict(event_id=r.event_id,site_id=site,reference_type='C0',rank=rank,event_anchor=anchor,control_anchor=z.date,control_year=z.year,distance=z.distance,selection_uses_LST=False))
                    if rank==1:anchors.append(('C0_RANK1',pd.Timestamp(z.date),-30,60))
                for name,col,lo in [('FIRST','t0_first_ge20',-45),('SUST','t0_sustained_ge20',-45),('SM','tSM_sustained_ge40',-30)]:
                    if pd.notna(getattr(r,col)):anchors.append((name,pd.Timestamp(getattr(r,col)),lo,60))
            frames=[]
            for source in ['TERRA','AQUA']:
                available=(day_month>=3)&(day_month<=10)
                if source=='AQUA':available&=days>=pd.Timestamp('2002-07-04')
                flags={}
                for period in ['day','night']:
                    request=np.zeros(len(days),bool);event_request=np.zeros(len(days),bool);C0_request=np.zeros(len(days),bool);off=int(source=='AQUA' and period=='night')
                    for role,anchor,lo,hi in anchors:
                        lo_date=anchor+pd.Timedelta(days=lo-off);hi_date=anchor+pd.Timedelta(days=hi-off);mask=(days>=lo_date)&(days<=hi_date)&available;request|=mask
                        if role=='C0_RANK1':C0_request|=mask
                        else:event_request|=mask
                        windows.append(dict(site_id=site,source=source,period=period,role=role,anchor=anchor,local_window_start=anchor+pd.Timedelta(days=lo),local_window_end=anchor+pd.Timedelta(days=hi),source_offset_days=-off,n_design_source_dates=int(mask.sum())))
                    baseline=np.zeros(len(days),bool)
                    for year in range(2001,2021):
                        doys=np.unique(dn[request&(day_year!=year)])
                        needed=np.zeros(365,bool)
                        if len(doys):needed[((doys[:,None]-1+np.arange(-15,16))%365).ravel()]=True
                        baseline|=(day_year==year)&available&needed[dn-1]
                    assert np.array_equal(request,event_request|C0_request)
                    flags['request_'+period+'_target']=request;flags['request_'+period+'_baseline']=baseline;flags['request_'+period+'_event']=event_request;flags['request_'+period+'_C0_reference']=C0_request
                a=pd.DataFrame({'site_id':site,'source':source,'image_date_utc':date_strings,**flags});a=a[a[list(flags)].any(axis=1)].copy();a['day_any_requirement']=a.request_day_target|a.request_day_baseline;a['night_any_requirement']=a.request_night_target|a.request_night_baseline;a['source_key']=a.site_id+'|'+source+'|'+a.image_date_utc;a['year']=day_year[a.index];a['month']=day_month[a.index];frames.append(a)
                baseline_rules.append(dict(site_id=site,source=source,baseline='2001-2020 same site/source/period, own image year excluded, circular no-leap imageDOY+/-15; median calculated after realLST returns',targets='frozen priority event FIRST/SUST/SM and C0rank1; sourceMarch-Oct and Aqua startup unchanged'))
            a=pd.concat(frames,ignore_index=True);assert a.source_key.is_unique
            a.to_csv(keysdir/(site+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':1})
            size.append(a.groupby(['source','year','month']).agg(source_keys=('source_key','size'),day_any_keys=('day_any_requirement','sum'),night_any_keys=('night_any_requirement','sum'),day_target_keys=('request_day_target','sum'),night_target_keys=('request_night_target','sum'),day_event_keys=('request_day_event','sum'),night_event_keys=('request_night_event','sum'),day_C0_keys=('request_day_C0_reference','sum'),night_C0_keys=('request_night_C0_reference','sum'),day_baseline_keys=('request_day_baseline','sum'),night_baseline_keys=('request_night_baseline','sum')).reset_index().assign(site_id=site))
        print('LOCAL_DEMAND_CHUNK',chunk.name,flush=True)
    pd.DataFrame(matchrows).to_csv(dest/'V42_FIXED_C0_CANDIDATES_AND_RANK1.csv',index=False);pd.DataFrame(support).to_csv(dest/'V42_C0_MATCH_SUPPORT.csv',index=False);pd.DataFrame(windows).to_csv(dest/'V42_EVENT_C0_WINDOWS.csv',index=False);pd.DataFrame(baseline_rules).to_csv(dest/'V42_LST_BASELINE_REQUIREMENTS.csv',index=False)
    sizes=pd.concat(size,ignore_index=True) if size else pd.DataFrame(columns=['source','year','month','source_keys','site_id']);sizes.to_csv(dest/'V42_MODIS_EXACT_SOURCE_YEAR_MONTH_SITE_SIZE.csv',index=False)
    blockmap=grid.set_index('site_id').apply(lambda r:'X'+str(int(r.native_column)//16)+'_Y'+str(int(r.native_row)//16),axis=1).to_dict();sizes['spatial_block_id']=sizes.site_id.map(blockmap)
    if len(sizes):sizes.groupby(['source','year','month','spatial_block_id']).agg(source_keys=('source_keys','sum'),day_any_keys=('day_any_keys','sum'),night_any_keys=('night_any_keys','sum'),n_sites=('site_id','nunique')).reset_index().to_csv(dest/'V42_MODIS_SOURCE_YEAR_MONTH_BLOCK_SIZE.csv',index=False)
    full=0
    for source in ['TERRA','AQUA']:
        mask=(day_month>=3)&(day_month<=10)
        if source=='AQUA':mask&=days>=pd.Timestamp('2002-07-04')
        full+=int(mask.sum())*len(set(target.site_id))
    exact=int(sizes.source_keys.sum()) if len(sizes) else 0
    jwrite(dict(status='ACTUAL_WATER_ONLY_LOCAL_DEMAND_COMPLETE_NO_CLOUD_TASKS',created_utc=stamp(),event_inventory_sha256=token,priority_events=len(target),thermal_sites=target.site_id.nunique(),BLIND12_excluded_sites=len(sealed),exact_source_keys=exact,full_season_daily_same_site_source_keys=full,ratio=exact/full if full else None,planning_recommendation='HYBRID_BY_SOURCE_YEAR_TILE: choose sparse required-key table where genuinely sparse, annual daily tiled extraction where demand is dense; record actual size, memory and retry scope before future task generation',C1='NOT_IDENTIFIABLE_NO_STANDARD_RELAXATION',GEE_tasks_generated=0),done)
    print('EXACT_REAL_EVENT_DEMAND_KEYS',exact,'FULL_SEASON_SAME_SITE_KEYS',full,'GEE tasks0')

if __name__=='__main__':main()
