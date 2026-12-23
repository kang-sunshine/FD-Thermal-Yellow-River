# -*- coding: utf-8 -*-
"""Actual-raster versus frozen96 values; full24 event replay only when complete."""
from common_v42 import *
import argparse

def verify(require_full=False):
    q=pd.read_csv(OUT/'V42_ANNUAL_FILE_QC.csv');years=q.loc[q.status.eq('PASS'),'year'].astype(int).tolist()
    data=pd.read_parquet(OUT/'V42_PILOT96_ACTUAL_VALUES_AVAILABLE_YEARS.parquet')
    data=data[data.year.isin(years)].copy();assert not data.duplicated(['site_id','year','pentad']).any()
    old=pd.concat([pd.read_csv(ROOT/f'data/climate_raw/FD_P2_ERA5_PENTAD_{s}.csv') for s in ['2001_2006','2007_2012','2013_2018','2019_2024']],ignore_index=True)
    for a in [old,data]:a['rzsm']=.07*a.sm0_7+.21*a.sm7_28+.72*a.sm28_100
    subset=old[old.year.isin(years)]
    joined=subset.merge(data,on=['site_id','year','pentad'],how='outer',suffixes=('_V3','_actual'),indicator=True,validate='one_to_one');summaries=[];values=[];badkeys=int(joined._merge.ne('both').sum())
    for var in VARS+['rzsm']:
        x=joined[var+'_V3'].to_numpy(float);y=joined[var+'_actual'].to_numpy(float);diff=y-x;finite=np.isfinite(x)&np.isfinite(y);same=finite&(x==y);within=finite&(abs(diff)<=1e-10)
        a=joined[['site_id','year','pentad']].copy();a['variable']=var;a['V3_value']=x;a['actual_raster_value']=y;a['difference']=diff;a['within1e_10']=within;a['exact_scalar_equal']=same
        a['difference_category']=np.select([~finite,same,within],['MISSING_OR_NONFINITE','EXACT_SCALAR_EQUAL','NUMERIC_PRECISION_WITHIN_PREDECLARED_TOLERANCE'],default='NUMERIC_DISCREPANCY_STOP');values.append(a)
        for year,idx in joined.groupby('year').groups.items():
            ix=np.asarray(list(idx));good=finite[ix]
            summaries.append(dict(year=int(year),variable=var,matched_values=len(ix),nonfinite_values=int((~good).sum()),exact_equal_values=int(same[ix].sum()),within1e_10_values=int(within[ix].sum()),max_absolute_difference=float(abs(diff[ix][good]).max()) if good.any() else np.nan,numeric_discrepancy_values=int((~within[ix]).sum()),status='PASS' if within[ix].all() and badkeys==0 else 'STOP'))
    save(pd.DataFrame(summaries),'V42_PILOT96_YEAR_VARIABLE_VALUE_QC.csv');pd.concat(values,ignore_index=True).to_parquet(OUT/'V42_PILOT96_ALL_AVAILABLE_VALUE_COMPARISONS.parquet',index=False)
    allpass=all(r['status']=='PASS' for r in summaries) and badkeys==0 and len(data)==len(years)*96*73
    complete=set(years)==set(range(2001,2025)) and q.status.eq('PASS').all()
    result=dict(completed_utc=now(),status='PASS_FULL24_VALUES_AND_EVENTS' if complete and allpass else 'PENDING_2016_FULL24_REPLAY' if allpass else 'STOP_VALUE_DISCREPANCY',available_years=years,missing_or_failed_years=q.loc[q.status.ne('PASS'),'year'].tolist(),actual_available_site_pentad_keys=len(data),scalar_values_compared=len(data)*6,available_value_gate='PASS' if allpass else 'STOP',tolerance_absolute=1e-10,alignment_gate='separate actual-raster pixel-center and transform checks in annual QC',full24_value_gate='PASS' if complete and allpass else 'PENDING' if allpass else 'STOP',full24_event_replay_gate='PENDING',full_basin_event_release_allowed=False,BLIND_temperature_reads=0)
    if complete and allpass:
        mod=frozen();scored=mod.calculate_percentiles(data,'rzsm').merge(data[['site_id','year','pentad','pentad_start']],on=['site_id','year','pentad'],validate='one_to_one');ev=mod.inventory(scored,'rzsm').fillna('');reference=pd.read_csv(ROOT/'data/reference/FD_P2_RZSM_EVENTS.csv').fillna('');differences=[]
        for eid in sorted(set(ev.event_id)|set(reference.event_id)):
            x=reference[reference.event_id.eq(eid)];y=ev[ev.event_id.eq(eid)]
            if not len(x) or not len(y):differences.append(dict(event_id=eid,field='EVENT_KEY',old='PRESENT' if len(x) else 'ABSENT',new='PRESENT' if len(y) else 'ABSENT'));continue
            for col in ev.columns:
                a=x.iloc[0][col];b=y.iloc[0][col]
                try:equal=np.isclose(float(a),float(b),atol=1e-9,rtol=0)
                except (ValueError,TypeError):equal=str(a)==str(b)
                if not equal:differences.append(dict(event_id=eid,field=col,old=a,new=b))
        save(pd.DataFrame(differences,columns=['event_id','field','old','new']),'V42_PILOT96_FULL24_EVENT_DIFFERENCES.csv')
        ev.to_csv(OUT/'V42_PILOT96_FULL24_REPLAY_EVENTS.csv',index=False)
        result.update(full24_event_replay_gate='PASS' if not differences else 'STOP_EVENT_DISCREPANCY',replayed_reference_events=len(ev),frozen_reference_events=len(reference),event_field_mismatches=len(differences),full_basin_event_release_allowed=not differences,status='PASS_FULL24_VALUES_AND_EVENTS' if not differences else 'STOP_EVENT_DISCREPANCY')
    jwrite(result,OUT/'V42_PILOT96_REPLAY_GATE.json');print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if require_full and not result['full_basin_event_release_allowed']:raise RuntimeError('Full24 and original96 actual-value/event replay gate is not PASS; no formal basin event outputs allowed.')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--require-full24',action='store_true');args=ap.parse_args();verify(args.require_full24)
