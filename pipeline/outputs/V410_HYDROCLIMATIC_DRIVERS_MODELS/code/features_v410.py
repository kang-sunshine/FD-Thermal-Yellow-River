# -*- coding: utf-8 -*-
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v410 import *
import rasterio
ERA=['t2m_C','td2m_C','tmax_C','tmin_C','precip_mm','u10_ms','v10_ms','swdown_Wm2','netSW_Wm2','netLW_Wm2','latent_down_Wm2','sensible_down_Wm2','vpd_hourly_mean_kPa']
def load_era(y,manifest,g):
 r=manifest[manifest['product'].eq('ERA_DAILY13')&manifest.year.eq(y)].iloc[0];path=reg(r.path);assert Path(path).exists() and sha(path)==r.sha256
 print('ERA_DAILY_FEATURE_READ',y,flush=True)
 with rasterio.Env(GDAL_CACHEMAX=1536<<20),rasterio.open(path) as ds:
  rr,cc=rasterio.transform.rowcol(ds.transform,g.lon,g.lat);names=list(ds.descriptions);dates=pd.date_range(f'{y}-01-01',f'{y}-12-31');assert names==[d.strftime('%Y%m%d')+'_'+f for d in dates for f in ERA];raw=ds.read();v=raw[:,rr,cc];del raw;v[v==ds.nodata]=np.nan
 return dates,v.reshape(len(dates),13,len(g))
def run():
 if (OUT/'V410_FEATURES_COMPLETE.json').exists():return
 g=read(P/'analysis_grid.csv');sid=pd.Index(g.site_id);ev=read(V48/'V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet');m=read(V49/'V49_FROZEN_C0_EVENT_REGISTRY.parquet');assert len(ev)==_fd_config.expected("selected_events") and len(m)==_fd_config.expected("rank_one_references")
 ev['query_key']=ev.site_id+'|'+ev.anchor.dt.strftime('%Y-%m-%d');m['control_query_key']=m.site_id+'|'+m.control_anchor.dt.strftime('%Y-%m-%d');queries=pd.concat([ev[['site_id','anchor','query_key']],m[['site_id','control_anchor','control_query_key']].rename(columns={'control_anchor':'anchor','control_query_key':'query_key'})],ignore_index=True).drop_duplicates('query_key').sort_values(['anchor','site_id']).reset_index(drop=True);queries['site_index']=sid.get_indexer(queries.site_id);assert queries.site_index.ge(0).all();parquet(queries,OUT/'V410_FEATURE_QUERY_REGISTRY.parquet');manifest=read(V47/'V47_ALL_DATASET_MANIFEST.csv');chunks=[];prev=None;prevy=None
 for y,q in queries.groupby(queries.anchor.dt.year):
  dest=OUT/f'feature_chunks/daily_{y}.parquet'
  if dest.exists():continue
  dates,cur=load_era(y,manifest,g)
  if y>2001:
   if prevy!=y-1:pdts,pr=load_era(y-1,manifest,g)
   else:pdts,pr=prev
   dts=pdts[-48:].append(dates);v=np.concatenate([pr[-48:],cur],axis=0)
  else:dts=dates;v=cur
  data=q[['query_key','site_id','anchor']].reset_index(drop=True).copy();idx=dts.get_indexer(q.anchor);assert (idx>=0).all();si=q.site_index.to_numpy();features={f:v[:,k] for k,f in enumerate(ERA) if f not in ['u10_ms','v10_ms']};features['netrad_Wm2']=features['netSW_Wm2']+features['netLW_Wm2'];features['wind_ms']=np.sqrt(v[:,5]**2+v[:,6]**2)
  for name,arr in features.items():
   valid=np.isfinite(arr);s=np.vstack([np.zeros((1,len(g))),np.where(valid,arr,0).cumsum(axis=0,dtype=float)]);n=np.vstack([np.zeros((1,len(g)),int),valid.cumsum(axis=0,dtype=np.int32)])
   for w in WINDOWS:
    lo=np.maximum(0,idx-w);num=s[idx,si]-s[lo,si];den=n[idx,si]-n[lo,si];val=num if name=='precip_mm' else np.divide(num,den,out=np.full(len(q),np.nan),where=den>0);val[den==0]=np.nan;data[f'pre_{name}_{w}']=val;data[f'audit_{name}_valid_days_{w}']=den
  for w in WINDOWS:data[f'window_start_{w}']=q.anchor.to_numpy()-np.timedelta64(w,'D');data[f'window_end_{w}']=q.anchor.to_numpy()-np.timedelta64(1,'D')
  parquet(data,dest);chunks.append(data);prev=(dates,cur);prevy=y;ledger('V410_FEATURE_INPUT_SHA256.csv')
 daily=pd.concat([read(p) for p in sorted((OUT/'feature_chunks').glob('daily_*.parquet'))],ignore_index=True);queries=queries.merge(daily.drop(columns=['site_id','anchor']),on='query_key',validate='one_to_one');root=[];noLeap=pd.date_range('2001-01-01','2024-12-31');noLeap=noLeap[~((noLeap.month==2)&(noLeap.day==29))];ends=noLeap.to_numpy()[4::5];query_by_site={s:q for s,q in queries.groupby('site_id')}
 for path in sorted((V42/'processed/event_chunks').glob('*/scores.parquet')):
  scores=read(path,columns=['site_id','pentad_start','rzsm','sm_percentile']);print('ROOTSM_FEATURE_CHUNK',path.parent.name,flush=True)
  for site,t in scores.groupby('site_id'):
   if site not in query_by_site:continue
   q=query_by_site[site];t=t.sort_values('pentad_start');assert len(t)==1752;values=t.rzsm.to_numpy();assert np.isfinite(values).all();expanded=np.repeat(values,5);prefix=np.r_[0,np.cumsum(expanded)];a=q.anchor.to_numpy(dtype='datetime64[ns]');pi=np.searchsorted(ends,a,side='left')-1;end=np.maximum(0,(pi+1)*5);out=q[['query_key']].copy();out['state_RootSM_last_completed']=np.where(pi>=0,values[np.maximum(pi,0)],np.nan);out['audit_RootSM_last_source_end']=pd.to_datetime(ends[np.maximum(pi,0)]);out['audit_RootSM_last_availability']=out.audit_RootSM_last_source_end+pd.Timedelta(days=1)
   for w in WINDOWS:
    start=np.searchsorted(noLeap.to_numpy(),a-np.timedelta64(w,'D'),side='left');num=prefix[end]-prefix[start];n=np.maximum(0,end-start);out[f'pre_RootSM_{w}']=np.divide(num,n,out=np.full(len(q),np.nan),where=n>0);out[f'audit_RootSM_proxy_valid_days_{w}']=n
   root.append(out)
 soil=pd.concat(root,ignore_index=True);assert soil.query_key.is_unique and len(soil)==len(queries);queries=queries.merge(soil,on='query_key',validate='one_to_one');parquet(queries,OUT/'V410_ALL_ROLE_QUERY_DRIVERS.parquet');data=ev.copy().merge(queries.drop(columns=['site_id','anchor','site_index']),on='query_key',validate='many_to_one');data['event_year']=data.year;day=data.anchor.dt.dayofyear-(data.anchor.dt.is_leap_year&data.anchor.dt.month.gt(2)).astype(int);data['season_sin']=np.sin(2*np.pi*(day-1)/365);data['season_cos']=np.cos(2*np.pi*(day-1)/365);data['cutoff_utc']=data.anchor
 # Event catalog features are usable only after the underlying full pentad has ended.
 for col in ['rapid_start','first_le20','t0_first_ge20','t0_sustained_ge20']:data[col]=pd.to_datetime(data[col])
 pentadEndMap=dict(zip(noLeap.to_numpy()[::5],ends));first_end=np.asarray([pentadEndMap[np.datetime64(x,'ns')] for x in data.first_le20],dtype='datetime64[ns]');first_available=first_end+np.timedelta64(1,'D');legal=first_available<=data.anchor.to_numpy();data['dev_rapid_to_first20_days']=(data.first_le20-data.rapid_start).dt.days.where(legal);data['dev_rapid_to_cutoff_days']=(data.anchor-data.rapid_start).dt.days;data['dev_decline_pct_per_pentad']=data.decline_pct_per_pentad.where(legal);data['dev_low_percentile']=data.low_percentile.where(legal);firstExitEnd=np.asarray([pentadEndMap[np.datetime64(x,'ns')] for x in data.t0_first_ge20],dtype='datetime64[ns]');exitLegal=firstExitEnd+np.timedelta64(1,'D')<=data.anchor.to_numpy();data['dev_first_exit_to_cutoff_days']=(data.anchor-data.t0_first_ge20).dt.days.where(exitLegal);data['audit_development_first20_availability']=first_available;data['audit_tSM_confirmation_not_before']=data.anchor+pd.Timedelta(days=10)
 lcpath=reg(manifest[manifest['product'].eq('LANDCOVER')].iloc[0].path)
 with rasterio.open(lcpath) as ds:
  rr,cc=rasterio.transform.rowcol(ds.transform,g.lon,g.lat);raw=ds.read()[:,rr,cc];raw[raw==ds.nodata]=np.nan;names=list(ds.descriptions);fields=[s.replace('lc_2001_','') for s in names if s.startswith('lc_2001_')];ii=sid.get_indexer(data.site_id)
  for field in fields:
   actual=np.full(len(data),np.nan);prior=np.full(len(data),np.nan)
   for y in range(2001,2025):
    mask=data.year.eq(y).to_numpy();actual[mask]=raw[names.index(f'lc_{y}_{field}'),ii[mask]]
    if y>2001:prior[mask]=raw[names.index(f'lc_{y-1}_{field}'),ii[mask]]
   data['lc_eventyear_'+field]=actual;data['lc_prior_'+field]=prior
 data['audit_landcover_eventyear']=data.year;data['audit_landcover_predictor_year']=np.where(data.year.gt(2001),data.year-1,np.nan)
 for end,expected in [('E1',_fd_config.expected("primary_e1_events")),('E3',_fd_config.expected("primary_e3_events"))]:
  a=read(V48/f'V48_{end}_EVENT_LEVEL.parquet',columns=['event_id','source','phase','value']);a=a[a.source.eq('ALL_SENSORS_EVENT_EQUAL')&a.phase.eq('POST4_10')&a.value.notna()];assert a.event_id.is_unique and len(a)==expected;data['target_'+end]=data.event_id.map(a.set_index('event_id').value)
 targets=read(V49/'V49_EVENT_EQUAL_EFFECTS.parquet');a=targets[targets.endpoint.eq('E2')&targets.analysis.eq('MAIN_COMMON_MIN1')];assert len(a)==_fd_config.expected("primary_e2_events") and a.event_id.is_unique;data['target_E2']=data.event_id.map(a.set_index('event_id').value);minor=targets[targets.endpoint.eq('E2')&targets.analysis.eq('MIN3')];data['audit_E2_MIN3']=data.event_id.isin(minor.event_id);data['audit_E2_MIN3_target']=data.event_id.map(minor.set_index('event_id').value)
 qcontrol=queries.set_index('query_key');controlmap=m.set_index('event_id');data['C0_anchor']=data.event_id.map(controlmap.control_anchor);data['C0_query_key']=data.event_id.map(controlmap.control_query_key);data['audit_C0_window_before_event_cutoff']=data.C0_anchor.lt(data.anchor)
 for col in [c for c in queries if c.startswith('pre_') or c.startswith('state_')]:
  data['C0_'+col]=data.C0_query_key.map(qcontrol[col]);data['C0_difference_'+col]=data[col]-data['C0_'+col]
 geo=read(V49/'V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv',usecols=['site_id','block_200km']);data=data.merge(geo,on='site_id',validate='many_to_one');assert len(data)==_fd_config.expected("selected_events") and data.event_id.is_unique;assert (data.audit_RootSM_last_availability<=data.cutoff_utc).all();assert data.loc[data.year.eq(2001),[c for c in data if c.startswith('lc_prior_')]].isna().all().all();parquet(data,OUT/'V410_EVENT_DRIVER_DATASET.parquet');sets=get_feature_sets(data);js(sets,OUT/'V410_FEATURE_SETS.json');features=[]
 for col in data:
  allowed=col in sets['M3'];group=feature_group(col) if allowed else 'AUDIT_OR_TARGET_ONLY';unit='m3/m3' if 'RootSM' in col else 'kPa' if 'vpd' in col else 'mm/window' if 'precip' in col else 'W/m2' if any(x in col for x in ['Wm2','netrad']) else 'degreeC' if any(x in col for x in ['t2m','td2m','tmax','tmin']) else 'fraction_or_metadata';features.append(dict(feature=col,group=group,unit=unit,main_prediction_allowed=allowed,missing_fraction=float(data[col].isna().mean()),availability='Strict UTC days ending before tSM; complete soil pentads only; prior-year LC' if allowed else 'Not eligible for main models; some fields require post-anchor or target/support information',source='FrozenERA13/V42scores/MCD12Q1/frozeneventcatalog',cutoff='tSM UTC00; anchor itself retrospectively ascertained'))
 save(features,'V410_FEATURE_REGISTRY.csv');support=[]
 for end in ['E1','E3','E2']:
  q=data[data['target_'+end].notna()]
  for col in sets['M3']:support.append(dict(endpoint=end,feature=col,n_events=len(q),n_sites=q.site_id.nunique(),missing=int(q[col].isna().sum()),missing_fraction=q[col].isna().mean()))
 save(support,'V410_SAMPLE_SUPPORT_AND_MISSINGNESS.csv');ledger('V410_FEATURE_INPUT_SHA256.csv');js(dict(status='COMPLETE',events=len(data),target_counts={e:int(data['target_'+e].notna().sum()) for e in ['E1','E3','E2']},feature_sets={m:len(v) for m,v in sets.items()},raw_temperatures_modified=False),OUT/'V410_FEATURES_COMPLETE.json');print('DRIVERS_COMPLETE',flush=True)
if __name__=='__main__':run()
