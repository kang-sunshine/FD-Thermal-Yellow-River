#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL Phase2C: frozen, reproducible pentad event screen.

USAGE:
  python FD_P2_C_EVENT_INVENTORY.py --input-dir path/to/GEE_CSV_dir --output-dir out
  python FD_P2_C_EVENT_INVENTORY.py --pilot-csv path/to/FD_V18_MERGED_ERA5_2001_2024.csv.gz --output-dir out

This is a REAL scientific screen, not a final causal model. No LST is inferred.
Primary drought definition: 40th->20th drop >=5 percentile/pentad, >=3 pentads,
exit at first >=20; sustained exit (3 consecutive >=20) is tracked separately.
Baseline: 2001-2020 ±2 same-season pentads, with leave-one-year-out for
baseline-period events. No leakage from 2021-24 into baseline.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_YEARS=np.arange(2001,2021)
ALL_YEARS=np.arange(2001,2025)
VAR='rzsm'

def load_input(args):
    if args.pilot_csv:
        d=pd.read_csv(args.pilot_csv)
        cols=['site_id','date_utc','sm0_7','sm7_28','sm28_100']
        if not set(cols)<=set(d.columns):raise ValueError('Pilot daily CSV fields missing')
        d['dt']=pd.to_datetime(d.date_utc)
        d=d.loc[~((d.dt.dt.month==2)&(d.dt.dt.day==29))].copy()
        d['year']=d.dt.dt.year
        d['d365']=d.dt.dt.dayofyear-((d.dt.dt.is_leap_year)&(d.dt.dt.month>2)).astype(int)
        d['pentad']=(d.d365-1)//5+1
        gp=d.groupby(['site_id','year','pentad'],as_index=False)
        d=gp.agg(pentad_start=('dt','min'),sm0_7=('sm0_7','mean'),
                 sm7_28=('sm7_28','mean'),sm28_100=('sm28_100','mean'))
        d['input_source']='V18_THREE_SITE_DAILY_REAGGREGATED'
    else:
        fs=sorted(Path(args.input_dir).glob('FD_P2_ERA5_PENTAD_*.csv'))
        if len(fs)!=4:raise ValueError('Expected 4 GEE pentad CSV files; found '+str(len(fs)))
        d=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
        need={'site_id','year','pentad','pentad_start','sm0_7','sm7_28','sm28_100'}
        if not need<=set(d.columns):raise ValueError(f'Missing grid fields: {need-set(d.columns)}')
        d['pentad_start']=pd.to_datetime(d.pentad_start)
        d['input_source']='FD_P2_GRID_ERA5_PENTAD'
    d['year']=d.year.astype(int);d['pentad']=d.pentad.astype(int)
    if d.duplicated(['site_id','year','pentad']).any():raise ValueError('Duplicate site/year/pentad')
    if not d.year.between(2001,2024).all() or not d.pentad.between(1,73).all():raise ValueError('Unexpected year/pentad')
    d['rzsm']=.07*d.sm0_7+.21*d.sm7_28+.72*d.sm28_100
    d['top_sm']=(.07*d.sm0_7+.21*d.sm7_28)/.28
    if not np.isfinite(d[['sm0_7','sm7_28','sm28_100','rzsm']].to_numpy(float)).all():
        raise ValueError('Missing/nonfinite soil-water values. Stop and audit GEE.')
    if not d[['sm0_7','sm7_28','sm28_100']].ge(0).all().all() or not d[['sm0_7','sm7_28','sm28_100']].le(1).all().all():
        raise ValueError('Soil moisture beyond [0,1]')
    expect=len(d.site_id.unique())*24*73
    if len(d)!=expect: raise ValueError(f'Incomplete record coverage {len(d)}/{expect}')
    return d

def calculate_percentiles(d,column='rzsm'):
    outs=[]
    for site,s in d.groupby('site_id',sort=True):
        grid=s.pivot(index='year',columns='pentad',values=column).reindex(index=ALL_YEARS,columns=np.arange(1,74))
        arr=grid.to_numpy(float)
        if np.isnan(arr).any():raise ValueError(f'Missing site-year-pentad at {site}')
        result=np.empty_like(arr)
        support=np.zeros_like(arr,dtype=int)
        for yi,year in enumerate(ALL_YEARS):
            reference_mask=(ALL_YEARS>=2001)&(ALL_YEARS<=2020)&(ALL_YEARS!=year)
            ref=arr[reference_mask,:]
            for pi in range(73):
                vals=ref[:,max(0,pi-2):min(73,pi+3)].ravel()
                x=arr[yi,pi]
                result[yi,pi]=100*(np.sum(vals<x)+.5*np.sum(vals==x))/len(vals)
                support[yi,pi]=len(vals)
        out=pd.DataFrame({'site_id':site,'year':np.repeat(ALL_YEARS,73),
              'pentad':np.tile(np.arange(1,74),24),'sm_percentile':result.ravel(),
              'baseline_n':support.ravel(),'sm_type':column})
        outs.append(out)
    return pd.concat(outs,ignore_index=True)

def inventory(scored,mode):
    results=[]
    for (site,year),s in scored.groupby(['site_id','year'],sort=True):
        s=s.sort_values('pentad').reset_index(drop=True)
        p=s.sm_percentile.to_numpy(float); dates=pd.to_datetime(s.pentad_start)
        busy_until=-1
        for j in range(1,73):
            if j<=busy_until or p[j]>20 or p[j-1]<=20:continue
            upstream=[i for i in range(max(0,j-4),j)
                      if p[i]>40 and (p[i]-p[j])/(j-i)>=5]
            if not upstream:continue
            i=max(upstream)
            onset=next((k for k in range(i+1,j+1) if p[k]<40),j)
            t_first=next((k for k in range(j+1,73) if p[k]>=20),None)
            if t_first is None or t_first-onset<3:continue
            # Distinguish observed first exit from a 3-pentad sustained exit.
            t_sust=next((k for k in range(j+1,71) if np.all(p[k:k+3]>=20)),None)
            t_sm=next((k for k in range((t_sust if t_sust is not None else t_first),72)
                       if np.all(p[k:k+2]>=40)),None)
            chosen=(t_sust if t_sust is not None else t_first)
            event_id=f'{site}_{year}_{int(s.pentad.iloc[j]):02d}'
            rec={'event_id':event_id,'site_id':site,'year':int(year),'sm_type':mode,
                 'rapid_start':dates.iloc[i].strftime('%Y-%m-%d'),
                 'dry_onset':dates.iloc[onset].strftime('%Y-%m-%d'),
                 'first_le20':dates.iloc[j].strftime('%Y-%m-%d'),
                 't0_first_ge20':dates.iloc[t_first].strftime('%Y-%m-%d'),
                 't0_sustained_ge20':(dates.iloc[t_sust].strftime('%Y-%m-%d') if t_sust is not None else ''),
                 'tSM_sustained_ge40':(dates.iloc[t_sm].strftime('%Y-%m-%d') if t_sm is not None else ''),
                 'decline_pct_per_pentad':round((p[i]-p[j])/(j-i),4),
                 'low_percentile':round(p[j],4),'duration_first_exit_pentads':t_first-onset,
                 'duration_sustained_exit_pentads':(t_sust-onset if t_sust is not None else None),
                 'warm_season_sustained_exit':(t_sust is not None and 5<=dates.iloc[t_sust].month<=8),
                 'duration_3to12_sustained':(t_sust is not None and 3<=t_sust-onset<=12),
                 'has_sm_recovery':t_sm is not None,
                 'water_delay_interval_start_days':(5*(t_sm-t_sust) if t_sm is not None and t_sust is not None else None),
                 'boundary_qa':'PENDING_VEGETATION_AND_BASIN_PIXEL_MASK'}
            rec['priority_for_thermal']=bool(rec['warm_season_sustained_exit'] and
                        rec['duration_3to12_sustained'] and rec['has_sm_recovery'])
            results.append(rec)
            busy_until=chosen+2  # avoid relabelling same spell immediately
    return pd.DataFrame(results)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input-dir',default='.')
    ap.add_argument('--pilot-csv');ap.add_argument('--output-dir',default='outputs')
    args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    d=load_input(args)
    allres=[]
    for col in ['rzsm','top_sm']:
        scores=calculate_percentiles(d,col)
        scores=scored=scores.merge(d[['site_id','year','pentad','pentad_start']],on=['site_id','year','pentad'],validate='one_to_one')
        scores.to_csv(out/f'FD_P2_{col.upper()}_PERCENTILES.csv',index=False)
        ev=inventory(scores,col)
        # Preserve native-grid site coordinates for later EVENT-SELECTIVE GEE LST extraction.
        if {'lon','lat'}.issubset(d.columns) and len(ev):
            meta=d[['site_id','lon','lat','grid_x','grid_y']].drop_duplicates('site_id')
            ev=ev.merge(meta,on='site_id',validate='many_to_one')
        ev.to_csv(out/f'FD_P2_{col.upper()}_EVENTS.csv',index=False)
        if len(ev):allres.append(ev)
    primary=pd.concat(allres,ignore_index=True) if allres else pd.DataFrame()
    if len(primary):
        keep=primary[(primary.sm_type=='rzsm')&primary.priority_for_thermal]
        keep=keep.sort_values(['year','site_id','t0_sustained_ge20'])
        keep.to_csv(out/'FD_P2_PREDECLARED_THERMAL_CANDIDATES.csv',index=False)
    summary={'input':str(args.pilot_csv or args.input_dir),'sites':int(d.site_id.nunique()),
             'pentads':len(d),'baseline':'2001-2020 leave-one-year-out for years in baseline; +/-2 pentads',
             'rhizosphere_weights':[.07,.21,.72],'thermal_lag_inference':'NOT_YET_ALLOWED'}
    if len(primary):
        summary.update({
           'all_candidate_events_rzsm':int((primary.sm_type=='rzsm').sum()),
           'sustained_priority_events_rzsm':int(((primary.sm_type=='rzsm')&primary.priority_for_thermal).sum()),
           'sustained_priority_events_2019_2022_rzsm':int(((primary.sm_type=='rzsm')&primary.priority_for_thermal&primary.year.isin([2019,2022])).sum()),
           'all_candidate_events_top_sm':int((primary.sm_type=='top_sm').sum())})
    (out/'FD_P2_RUN_QC.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
