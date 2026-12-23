#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gated24-year local basin census. Never publishes before full96 replay PASS.

python V42_RUN_FULL_BASIN.py --sites-per-chunk 128
Input sources are immutable accepted GeoTIFFs, including losslessly merged2016.
"""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'code'))
from common_v42 import *
from verify_pilot96_v42 import verify
stamp=now

def pixel_cache(sources,g):
    caches={};manifest_hash=sha(OUT/'V42_FULL_BASIN_GRID_MANIFEST.csv')
    for r in sources.sort_values('year').itertuples():
        folder=OUT/f'processed/native_pixel_cache/year={r.year}';folder.mkdir(parents=True,exist_ok=True);marker=folder/'COMPLETE.json';array=folder/'native_values.npy'
        if marker.exists():
            prev=json.loads(marker.read_text(encoding='utf-8'))
            if prev['source_sha256']!=r.sha256 or prev['grid_sha256']!=manifest_hash:raise RuntimeError('Native value cache provenance changed; no overwrite.')
            caches[r.year]=array;continue
        p=Path(r.path);st=p.stat()
        if st.st_size!=r.bytes or st.st_mtime_ns!=r.mtime_ns or sha(p)!=r.sha256:raise RuntimeError(f'{r.year}: accepted source changed since QC.')
        with rasterio.open(p) as src:
            rr,cc=rasterio.transform.rowcol(src.transform,g.lon.to_numpy(),g.lat.to_numpy());raw=src.read();values=raw[:,np.asarray(rr),np.asarray(cc)]
        # Lossless extraction of existing803 bands, not a new pentad aggregation.
        if array.exists():raise RuntimeError('Uncommitted pixel cache exists; review it before retry.')
        np.save(array,values,allow_pickle=False)
        jwrite(dict(source_path=str(p),source_sha256=r.sha256,grid_sha256=manifest_hash,shape=list(values.shape),dtype=str(values.dtype),NoData=-9999,operation='lossless native pixel extraction only, no averaging or filling',created_utc=now()),marker)
        caches[r.year]=array;print('NATIVE_CACHE_ACTUAL',r.year,flush=True)
    return caches

def load_sites(g,sites,caches):
    idx=g.reset_index().set_index('site_id')['index'].reindex(sites).to_numpy();frames=[]
    for y,path in sorted(caches.items()):
        a=np.load(path,mmap_mode='r',allow_pickle=False);n=len(sites);d=pd.DataFrame({'site_id':np.repeat(sites,73),'year':y,'pentad':np.tile(np.arange(1,74),n),'pentad_start':np.tile(starts(y),n)})
        for i,f in enumerate(FIELDS):
            x=np.asarray(a[np.arange(i,803,11)[:,None],idx[None,:]]).T.ravel();d[f]=np.where(x==-9999,np.nan,x)
        d['rzsm']=.07*d.sm0_7+.21*d.sm7_28+.72*d.sm28_100
        d['soil_complete']=np.isfinite(d[VARS[:3]]).all(axis=1)&d[['n_'+v for v in VARS[:3]]].eq(5).all(axis=1)
        d['hydrothermal_complete']=np.isfinite(d[VARS]).all(axis=1)&d[['n_'+v for v in VARS]].eq(5).all(axis=1);frames.append(d)
    return pd.concat(frames,ignore_index=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sites-per-chunk',type=int,default=128);args=ap.parse_args()
    if args.sites_per_chunk<1:raise ValueError('Invalid chunk size.')
    if (OUT/'V42_ACTUAL_EVENT_INVENTORY_STATUS.json').exists():raise RuntimeError('Formal event census already frozen; no implicit rerun.')
    q=pd.read_csv(OUT/'V42_ANNUAL_FILE_QC.csv')
    if len(q)!=24 or set(q.year)!=set(range(2001,2025)) or not q.status.eq('PASS').all():raise RuntimeError('PENDING complete24 annualQC: no basin events computed or released.')
    # Critical ordering: full real96 values AND original event replay BEFORE ANY
    # full-basin chunk, formal output or local LST demand calculation.
    gate=verify(require_full=True)
    if not gate['full_basin_event_release_allowed']:raise RuntimeError('96 replay gate not PASS.')
    sources=source_table();g=grid().sort_values(['native_column','native_row']).reset_index(drop=True)
    source_manifest_grid=grid() # native cache uses original grid-index order
    caches=pixel_cache(sources,source_manifest_grid);module=frozen()
    signature=dict(sources=sources[['year','sha256']].sort_values('year').to_dict('records'),grid_sha256=sha(OUT/'V42_FULL_BASIN_GRID_MANIFEST.csv'),frozen_algorithm_sha256=sha(OUT/'references/FD_P2_C_EVENT_INVENTORY.py'),workflow_sha256=sha(__file__),sites_per_chunk=args.sites_per_chunk)
    token=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest();all_events=[];all_support=[]
    event_cols=[c for c in pd.read_csv(ROOT/'data/reference/FD_P2_RZSM_EVENTS.csv',nrows=0).columns if c not in ['lon','lat','grid_x','grid_y']]
    for chunk,start in enumerate(range(0,len(g),args.sites_per_chunk)):
        sites=g.site_id.iloc[start:start+args.sites_per_chunk].tolist();folder=OUT/f'processed/event_chunks/chunk{chunk:04d}';folder.mkdir(parents=True,exist_ok=True);done=folder/'COMPLETE.json'
        if done.exists():
            if json.loads(done.read_text(encoding='utf-8'))['run_token']!=token:raise RuntimeError('Completed event chunk code/input changed; preserve it.')
        else:
            d=load_sites(source_manifest_grid,sites,caches);assert len(d)==len(sites)*1752 and not d.duplicated(['site_id','year','pentad']).any()
            support=d.groupby('site_id').agg(actual_pentads=('pentad','size'),complete_soil_pentads=('soil_complete','sum'),complete_hydrothermal_pentads=('hydrothermal_complete','sum')).reindex(sites).reset_index();support['complete24_soil']=support.complete_soil_pentads.eq(1752);support['complete24_hydrothermal']=support.complete_hydrothermal_pentads.eq(1752)
            valid=set(support.loc[support.complete24_soil,'site_id']);a=d[d.site_id.isin(valid)]
            if len(a):
                score=module.calculate_percentiles(a,'rzsm').merge(a[['site_id','year','pentad','pentad_start','rzsm','t2m_C','precip5_mm']],on=['site_id','year','pentad'],validate='one_to_one');events=module.inventory(score,'rzsm')
                if not len(events):events=pd.DataFrame(columns=event_cols)
            else:score=pd.DataFrame(columns=['site_id','year','pentad','pentad_start','rzsm','sm_percentile','baseline_n','sm_type']);events=pd.DataFrame(columns=event_cols)
            minimum=[]
            # Cache73-value site/year arrays once; no event/date definition changes.
            groups={}
            for key,z in a.groupby(['site_id','year']):
                groups[key]=(pd.to_datetime(z.pentad_start).to_numpy(),z.rzsm.to_numpy(float))
            for e in events.itertuples():
                dates,rz=groups[(e.site_id,e.year)];lo=np.datetime64(e.dry_onset);hi=np.datetime64(e.t0_first_ge20)
                v=rz[(dates>=lo)&(dates<hi)]
                if e.t0_sustained_ge20:
                    hs=np.datetime64(e.t0_sustained_ge20);v2=rz[(dates>=lo)&(dates<hs)]
                    minimum_sust=float(v2.min()) if len(v2) else np.nan;n_sust=len(v2)
                else:
                    minimum_sust=np.nan;n_sust=np.nan
                minimum.append(dict(event_id=e.event_id,event_min_rzsm_FIRST_spell_m3m3=float(v.min()) if len(v) else np.nan,event_min_rzsm_SUST_spell_m3m3=minimum_sust,n_actual_RZSM_pentads_FIRST_spell=len(v),n_actual_RZSM_pentads_SUST_spell=n_sust))
            if minimum:events=events.merge(pd.DataFrame(minimum),on='event_id',validate='one_to_one')
            else:
                for c in ['event_min_rzsm_FIRST_spell_m3m3','event_min_rzsm_SUST_spell_m3m3','n_actual_RZSM_pentads_FIRST_spell','n_actual_RZSM_pentads_SUST_spell']:events[c]=pd.Series(dtype=float)
            events.to_csv(folder/'events.csv',index=False);score.to_parquet(folder/'scores.parquet',index=False);support.to_csv(folder/'site_support.csv',index=False)
            jwrite(dict(status='COMPLETE_ACTUAL_BLOCK',run_token=token,events=len(events),sites=len(sites),created_utc=now()),done)
        all_events.append(pd.read_csv(folder/'events.csv'));all_support.append(pd.read_csv(folder/'site_support.csv'));print('EVENT_BLOCK',chunk+1,flush=True)
    e=pd.concat(all_events,ignore_index=True);e=e.merge(g[['site_id','lon','lat','grid_x','grid_y','pilot_group','temperature_access']],on='site_id',validate='many_to_one');e['termination_to_SM_calendar_days']=(pd.to_datetime(e.tSM_sustained_ge40)-pd.to_datetime(e.t0_sustained_ge20)).dt.days;e['V42_detector']='UNCHANGED_V3_YEAR_BOUNDED'
    support=pd.concat(all_support,ignore_index=True);stats=support.merge(g,on='site_id',validate='one_to_one')
    summaries=e.groupby('site_id').agg(event_count=('event_id','size'),priority_event_count=('priority_for_thermal','sum'),mean_duration_FIRST_pentads=('duration_first_exit_pentads','mean'),median_duration_FIRST_pentads=('duration_first_exit_pentads','median'),mean_duration_SUST_pentads=('duration_sustained_exit_pentads','mean'),median_duration_SUST_pentads=('duration_sustained_exit_pentads','median'),mean_decline_pct_per_pentad=('decline_pct_per_pentad','mean'),mean_event_min_rzsm_m3m3=('event_min_rzsm_FIRST_spell_m3m3','mean'),mean_t0_SM_nominal_days=('water_delay_interval_start_days','mean'),median_t0_SM_nominal_days=('water_delay_interval_start_days','median'),mean_t0_SM_calendar_days=('termination_to_SM_calendar_days','mean')).reset_index();stats=stats.merge(summaries,on='site_id',how='left',validate='one_to_one');valid=stats.complete24_soil
    for c in ['event_count','priority_event_count']:stats.loc[valid,c]=stats.loc[valid,c].fillna(0)
    stats['valid_grid_years']=np.where(valid,24,0);stats['events_per_grid_year']=stats.event_count/np.where(valid,24,np.nan)
    metric_support=[];metrics=[('event_count','event_id'),('events_per_grid_year','event_id'),('mean_duration_FIRST_pentads','duration_first_exit_pentads'),('median_duration_FIRST_pentads','duration_first_exit_pentads'),('mean_duration_SUST_pentads','duration_sustained_exit_pentads'),('median_duration_SUST_pentads','duration_sustained_exit_pentads'),('mean_decline_pct_per_pentad','decline_pct_per_pentad'),('mean_event_min_rzsm_m3m3','event_min_rzsm_FIRST_spell_m3m3'),('mean_t0_SM_nominal_days','water_delay_interval_start_days'),('median_t0_SM_nominal_days','water_delay_interval_start_days'),('mean_t0_SM_calendar_days','termination_to_SM_calendar_days')]
    for metric,column in metrics:
        counts=e.groupby('site_id')[column].count();a=stats[['site_id','lon','lat','complete24_soil','valid_grid_years',metric]].rename(columns={metric:'value'}).copy();a['metric']=metric;a['n_valid_events']=a.site_id.map(counts).fillna(0).astype(int);a.loc[~a.complete24_soil,'n_valid_events']=0;a['map_value_supported']=a.complete24_soil&(a.value.notna());metric_support.append(a)
    year=e.groupby('year').agg(events=('event_id','size'),event_sites=('site_id','nunique'),priority_events=('priority_for_thermal','sum'),events_with_SM_lag=('water_delay_interval_start_days','count'),events_with_RZSM_min=('event_min_rzsm_FIRST_spell_m3m3','count')).reindex(range(2001,2025),fill_value=0).reset_index();year['valid_soil_grids']=int(valid.sum());year['geometric_grids']=len(g)
    # Only now publish formal tables: real24 +96gate had passed before blocks.
    save(e,'V42_FULL_BASIN_EVENTS.csv');save(stats,'V42_GRID_EVENT_METRICS.csv');save(pd.concat(metric_support,ignore_index=True),'V42_MAP_METRIC_SUPPORT.csv');save(year,'V42_YEAR_EVENT_SPATIAL_SUPPORT.csv')
    jwrite(dict(status='ACTUAL_FULL_BASIN_CENSUS_RELEASED',created_utc=now(),run_token=token,geometry_sites=len(g),complete24_soil_sites=int(valid.sum()),events=len(e),priority_events=int(e.priority_for_thermal.sum()),pilot96_consistency_gate='PASS',BLIND_temperature_reads=0,models=0,figures=0),OUT/'V42_ACTUAL_EVENT_INVENTORY_STATUS.json')
    print('FORMAL_EVENT_CENSUS_COMPLETE',len(e),'valid soil grids',int(valid.sum()),flush=True)

if __name__=='__main__':main()
