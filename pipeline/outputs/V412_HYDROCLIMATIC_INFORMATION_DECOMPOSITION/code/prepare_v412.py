# coding: utf-8
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v412 import *
TEMP=['process_'+c+'_change' for c in ['t2m_C','tmax_C','tmin_C']]
RAD=['process_'+c+'_change' for c in ['swdown_Wm2','netSW_Wm2','netLW_Wm2','netrad_Wm2']]
WATER=['process_'+c+'_change' for c in ['RootSM','vpd_hourly_mean_kPa','precip_mm']]
ENERGY=['process_'+c+'_change' for c in ['latent_down_Wm2','sensible_down_Wm2','u10_ms','v10_ms','wind_ms']]
def run():
 if (OUT/'V412_PREPARATION_COMPLETE.json').exists():return
 d=read(V411/'V411_EVENT_PHYSICAL_FEATURES.parquet');p=read(V411/'V411_TRACK_B_PROCESS_FEATURES.parquet');fs=json.loads((V411/'V411_FEATURE_SETS.json').read_text(encoding='utf-8-sig'));P1=fs['P1'];process=[c for c in p if c.startswith('process_')];other=[c for c in process if c not in TEMP+RAD];groups={'A0':P1,'A1_TEMPERATURE':TEMP,'A2_RADIATION':RAD,'A3_OTHER':other,'WATER':WATER,'ENERGY':ENERGY};models={'B0':P1,'B1':P1+[c for c in process if c in TEMP],'B2':P1+[c for c in process if c in RAD],'B3':P1+[c for c in process if c in TEMP+RAD],'B4':P1+process,'BW':P1+[c for c in process if c in TEMP+RAD+WATER],'BE':P1+[c for c in process if c in TEMP+RAD+ENERGY]};js(models,OUT/'V412_MODEL_FEATURES.json');js(groups,OUT/'V412_GROUP_COLUMNS.json');assert len(P1)==141 and len(process)==16
 records=[]
 for group,cols in groups.items():
  for c in cols:
   unit='m3/m3' if 'RootSM' in c else 'kPa' if 'vpd' in c else 'degreeC' if any(x in c for x in ['t2m','td2m','tmax','tmin']) else 'W/m2' if 'Wm2' in c else 'mm/day' if 'precip' in c else 'm/s' if any(x in c for x in ['wind','u10','v10']) else 'see frozen V411 dictionary'
   records.append(dict(group=group,feature=c,unit=unit,source='V411 frozen P1' if group=='A0' else 'V411 support-aligned ERA/pentad proxy process matrix',summary='strict pre-tSM input; frozen historical catalog conditional' if group=='A0' else 'POST4_10-PRE30_6; E2 event minus C0 change; sensor-equal',time='antecedent' if group=='A0' else 'retrospective contemporaneous',main=True))
 records.append(dict(group='UNAVAILABLE',feature='downwelling_longwave_radiation',unit='W/m2',source='not present in acquired ERA13; netLW is NET LONGWAVE, not downwelling',main=False));records.append(dict(group='DERIVED_AUDIT_ONLY',feature='DTR_change',unit='degreeC',source='process_tmax_C_change - process_tmin_C_change',main=False,summary='deterministic redundant audit; not added to preserve V411 B4 feature space'));save(records,'V412_FEATURE_GROUP_DEFINITIONS.csv');p=p.copy();p['audit_DTR_change']=p.process_tmax_C_change-p.process_tmin_C_change;parquet(p,OUT/'V412_FROZEN_PROCESS_MATRIX.parquet')
 legacy=read(V48/'V48_E3_EVENT_LEVEL.parquet');canon=legacy[legacy.source.eq('ALL_SENSORS_EVENT_EQUAL')&legacy.phase.eq('POST4_10')&legacy.value.notna()].copy();assert len(canon)==_fd_config.expected("primary_e3_events") and canon.event_id.is_unique;key=canon.set_index('event_id');raw=[];support=[]
 for year in range(2001,2025):
  sat=read(V48/f'event_chunks/{year}/SATELLITE_EFFECTS.parquet');sat=sat[sat.endpoint.eq('E3')&sat.phase.eq('POST4_10')&sat.variant.eq('MAIN_PHYSICAL_DAY')&sat.value.notna()]
  for src in ['TERRA','AQUA']:
   z=read(V48/f'event_chunks/{year}/{src}_ACTUAL_PHYSICAL_PAIRS.parquet');z=z[z.event_id.isin(sat.loc[sat.source.eq(src),'event_id'])&z.phase.isin(['PRE30_6','POST4_10'])]
   if z.empty:continue
   agg=z.groupby(['event_id','phase'])[['day_anomaly_C','night_anomaly_C','D_C']].mean().unstack('phase');result=pd.DataFrame({name:agg[(col,'POST4_10')]-agg[(col,'PRE30_6')] for name,col in [('DAY_RAW','day_anomaly_C'),('NIGHT_RAW','night_anomaly_C'),('E3_RAW','D_C')]}).reset_index();result['source']=src;raw.append(result);ns=z.groupby(['event_id','phase']).size().unstack('phase');ns=ns.rename(columns={'PRE30_6':'n_pre_pairs','POST4_10':'n_post_pairs'}).reset_index();ns['source']=src
   rec=z.groupby('event_id').agg(n_pair_dates=('physical_date','size'),night_conditional_recovery_dates=('night_recovery_share',lambda s:int(s.gt(0).sum())),night_native_strict_temperature_dates=('night_native_temperature_available',lambda s:int(s.sum()))).reset_index();support.append(ns.merge(rec,on='event_id',validate='one_to_one'));parquet(z[['event_id','site_id','source','phase','physical_date','day_source_date','night_source_date','relative_day','night_recovery_share','night_native_temperature_available']],OUT/f'paired_date_references/{year}_{src}.parquet')
  print('PAIR_COMPONENT_RECONSTRUCTION',year,flush=True)
 raw=pd.concat(raw,ignore_index=True);recon=raw.groupby('event_id')[['DAY_RAW','NIGHT_RAW','E3_RAW']].mean();out=d[d.target_E3.notna()][['event_id','site_id','event_year','anchor','block_200km','lat','lon','pilot_group','audit_E2_MIN3']].copy();out['DAY_COMPONENT']=out.event_id.map(key.paired_day_change);out['NIGHT_COMPONENT']=out.event_id.map(key.paired_night_change);out['E3_FROZEN']=out.event_id.map(key.value)
 for c in ['DAY_RAW','NIGHT_RAW','E3_RAW']:out[c]=out.event_id.map(recon[c])
 out['audit_DAY_reconstruction_error']=out.DAY_RAW-out.DAY_COMPONENT;out['audit_NIGHT_reconstruction_error']=out.NIGHT_RAW-out.NIGHT_COMPONENT;out['audit_E3_reconstruction_error']=out.E3_RAW-out.E3_FROZEN;out['audit_identity_error']=out.NIGHT_COMPONENT-out.DAY_COMPONENT-out.E3_FROZEN;tol=1e-12;err=out.filter(regex='error$').abs().max().to_dict();assert max(err.values())<=tol,err;assert set(out.event_id)==set(canon.event_id);assert np.array_equal(out.DAY_COMPONENT,out.event_id.map(key.paired_day_change));assert np.array_equal(out.NIGHT_COMPONENT,out.event_id.map(key.paired_night_change));parquet(out,OUT/'V412_DAY_NIGHT_COMPONENT_EVENT_DATA.parquet');parquet(pd.concat(support,ignore_index=True),OUT/'V412_PAIRED_SOURCE_SUPPORT.parquet');parquet(raw,OUT/'V412_COMPONENT_RECONSTRUCTION_BY_SENSOR.parquet')
 missing=[]
 for end in ['E1','E3','E2']:
  q=d[d['target_'+end].notna()].merge(p[p.endpoint.eq(end)].drop(columns='endpoint'),on='event_id',validate='one_to_one');m=q[['event_id','site_id','event_year','block_200km']].copy();m['endpoint']=end
  for c in models['B4']:m['missing_'+c]=q[c].isna().to_numpy()
  parquet(m,OUT/f'missing_indicators/{end}.parquet')
  for c in models['B4']:missing.append(dict(endpoint=end,feature=c,n_events=len(q),missing=int(q[c].isna().sum()),missing_fraction=q[c].isna().mean()))
  assert q.event_id.is_unique and len(q)=={'E1':_fd_config.expected("primary_e1_events"),'E3':_fd_config.expected("primary_e3_events"),'E2':_fd_config.expected("primary_e2_events")}[end]
 save(missing,'V412_FEATURE_SUPPORT_AND_MISSINGNESS.csv')
 # Freeze exact pre-existing split IDs, parameters and tree count, prior to new outcomes.
 design=[]
 for end in ['E1','E3','E2']:
  for job in [f'spatial_{k}' for k in range(1,6)]+['temporal_reused_FORWARD']:
   path=V411/f'models/{end}/{job}/A_P1_LGB';info=json.loads((reg(path/'evaluation.json')).read_text(encoding='utf-8-sig'));oldB=json.loads((reg(V411/f'models/{end}/{job}/B_P1_LGB/evaluation.json')).read_text(encoding='utf-8-sig'));assert oldB['features']==models['B4'];ids=read(path/'split_ids.parquet');parquet(ids,OUT/f'frozen_splits/{end}/{job}.parquet');design.append(dict(parent=end,job=job,parameters=info['parameters'],iteration=info['iteration'],legacy_B4_iteration=oldB['iteration'],source_A=str(path),source_B4=str(V411/f'models/{end}/{job}/B_P1_LGB')))
  select=read(V411/'V411_ROLLING_DEVELOPMENT_RESULTS.csv');sel=json.loads((reg(V411/f'tuning/{end}/temporal_reused_FORWARD/LGB/selected.json')).read_text(encoding='utf-8-sig'))['selected'];folder=V411/f'tuning/{end}/temporal_reused_FORWARD/LGB/promoted_{sel["candidate"]:02d}';r=json.loads((reg(folder/'result.json')).read_text(encoding='utf-8-sig'))
  for cutoff in [2014,2017]:
   row=[z for z in r['rows'] if z['inner_validation']=='rolling_development' and z['inner_fold'].startswith(str(cutoff))][0];ids=read(folder/f'rolling_{cutoff}_ids.parquet').rename(columns={});ids['role']=ids.role.replace({'development_validation':'test'});parquet(ids,OUT/f'frozen_splits/{end}/rolling_{cutoff}.parquet');design.append(dict(parent=end,job=f'rolling_{cutoff}',parameters=sel['parameters'],iteration=row['iteration'],source_A=str(folder),historical_B0_prediction=str(folder/f'rolling_{cutoff}_predictions.parquet'),rolling_status='historical DEVELOPMENT used for selection; frozen endpoint/reference future information, not strict prospective simulation'))
 js(design,OUT/'V412_FROZEN_CAPACITY_AND_SPLITS.json');js(dict(seed=SEED,targets=['E1','E3','E2','DAY_COMPONENT','NIGHT_COMPONENT'],models=models,capacity='same inherited A_P1_LGB parameters AND tree count within target/fold; components use E3 capacity',feature_basis='exact V411 stage changes; PRE/POST levels retained as support audit, not extra core features',missing_indicators='saved audit-only to preserve B0/B4 feature definition; train median/mode only',B4_status='same input as legacy B_P1_LGB, possibly different tree count; legacy replay separately audited',component_tolerance=tol,component_errors=err,selection='no new tuning or early stopping; no 2021-2024 selection',interpretation_cap_per_fold=2000,bootstrap_replicates=1000,ALE2_min_cell_count=20,raw_downwelling_LW_available=False,scientific_stop='after V412 only'),OUT/'V412_DESIGN_FROZEN.json');ledger('V412_PREPARATION_INPUT_SHA256.csv');js(dict(status='COMPLETE',component_events=len(out),component_errors=err,component_precision=tol),OUT/'V412_PREPARATION_COMPLETE.json');print('PREPARATION_COMPLETE',err,flush=True)
if __name__=='__main__':run()


