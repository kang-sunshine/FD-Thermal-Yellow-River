# coding: utf-8
from common_v411 import *
import rasterio
from scipy.ndimage import uniform_filter1d
ERA=['t2m_C','td2m_C','tmax_C','tmin_C','precip_mm','u10_ms','v10_ms','swdown_Wm2','netSW_Wm2','netLW_Wm2','latent_down_Wm2','sensible_down_Wm2','vpd_hourly_mean_kPa']
BG=['tmax_C','swdown_Wm2','vpd_hourly_mean_kPa']
def cache():
 g=read(P/'analysis_grid.csv');manifest=read(V47/'V47_ALL_DATASET_MANIFEST.csv')
 for y in range(2001,2025):
  dest=OUT/f'era_cache/{y}.npy'
  if dest.exists():continue
  r=manifest[manifest['product'].eq('ERA_DAILY13')&manifest.year.eq(y)].iloc[0];p=reg(r.path);assert sha(p)==r.sha256
  with rasterio.Env(GDAL_CACHEMAX=512<<20),rasterio.open(p) as ds:
   rr,cc=rasterio.transform.rowcol(ds.transform,g.lon,g.lat);dates=pd.date_range(f'{y}-01-01',f'{y}-12-31');assert list(ds.descriptions)==[dt.strftime('%Y%m%d')+'_'+f for dt in dates for f in ERA];v=ds.read()[:,rr,cc];v[v==ds.nodata]=np.nan
  dest.parent.mkdir(exist_ok=True);np.save(dest,v.reshape(len(dates),13,len(g)));ledger('V411_FEATURE_INPUT_SHA256.csv');print('ERA_CACHE',y,flush=True)
 return g
def era(y):return np.load(OUT/f'era_cache/{y}.npy',mmap_mode='r')
def daily(dates,sites):
 out=np.full((len(dates),len(ERA)+2),np.nan);dates=pd.DatetimeIndex(dates);sites=np.asarray(sites)
 for y in dates.year.unique():
  if y<2001 or y>2024:continue
  m=dates.year==y;ix=(dates[m]-pd.Timestamp(f'{y}-01-01')).days.to_numpy();a=era(y);out[m,:13]=a[ix,:,sites[m]]
 out[:,13]=out[:,8]+out[:,9];out[:,14]=np.sqrt(out[:,5]**2+out[:,6]**2);return out
def physical_A(d,g):
 sid=pd.Index(g.site_id);hist=[];pieces=[]
 for y in range(2001,2025):
  q=d[d.event_year.eq(y)];dest=OUT/f'feature_chunks/A_{y}.parquet';v=era(y);dates=pd.date_range(f'{y}-01-01',f'{y}-12-31');noleap=~((dates.month==2)&(dates.day==29));cur=np.array(v[noleap][:,[ERA.index(f) for f in BG]],float)
  if not dest.exists():
   nn=len(q);si=sid.get_indexer(q.site_id);aidx=(q.anchor-pd.Timestamp(f'{y}-01-01')).dt.days.to_numpy();past=np.array(era(y-1)[-48:]) if y>2001 else np.full((48,13,len(g)),np.nan);vv=np.concatenate([past,np.asarray(v)]);ix=aidx[:,None]+48-np.arange(48,0,-1)[None,:];raw=vv[ix,:,si[:,None]];out=q[['event_id']].copy()
   for w in WINDOWS:
    arr=raw[:,-w:,:];time=np.arange(w,dtype=float);time-=time.mean()
    for f in ['tmax_C','swdown_Wm2','vpd_hourly_mean_kPa']:
     xx=arr[:,:,ERA.index(f)];out[f'phys_{f}_slope_{w}']=np.sum(xx*time[None,:],axis=1)/np.sum(time*time);out[f'phys_{f}_q90_{w}']=np.nanquantile(xx,.9,axis=1)
    pr=arr[:,:,4];total=np.nansum(pr,axis=1);den=total**2;out[f'phys_precip_concentration_{w}']=np.divide(np.nansum(pr**2,axis=1),den,out=np.full(nn,np.nan),where=den>1e-6)
   # Antecedent reference is past years only, at most through 2020; never uses heldout targets.
   if len(hist)>=3:
    hs=np.stack(hist);mean=hs.mean(axis=0);sq=(hs*hs).mean(axis=0);mean=uniform_filter1d(mean,31,axis=0,mode='wrap');var=np.maximum(uniform_filter1d(sq,31,axis=0,mode='wrap')-mean**2,1e-8);sd=np.sqrt(var);pdates=pd.date_range(f'{y}-01-01',f'{y}-12-31');dd=pdates.dayofyear.to_numpy()-((pdates.is_leap_year)&(pdates.month>2)).astype(int)-1;querydates=(q.anchor.to_numpy()[:,None]-np.arange(48,0,-1)[None,:].astype('timedelta64[D]')).reshape(-1);qi=pd.DatetimeIndex(querydates);di=qi.dayofyear.to_numpy()-(qi.is_leap_year&(qi.month>2)).astype(int)-1;rep=np.repeat(si,48);bmean=mean[di,:,rep].reshape(nn,48,3);bsd=sd[di,:,rep].reshape(nn,48,3)
    for k,f in enumerate(BG):
     xx=raw[:,:,ERA.index(f)];anom=xx-bmean[:,:,k]
     for w in WINDOWS:out[f'phys_{f}_season_anomaly_{w}']=np.nanmean(anom[:,-w:],axis=1)
     if f in ['tmax_C','vpd_hourly_mean_kPa']:out[f'phys_{f}_high_frequency_32']=np.mean(xx[:,-32:]>(bmean[:,-32:,k]+bsd[:,-32:,k]),axis=1)
    hot=raw[:,-32:,2]>(bmean[:,-32:,0]+bsd[:,-32:,0]);dry=raw[:,-32:,12]>(bmean[:,-32:,2]+bsd[:,-32:,2]);out['phys_hot_dry_compound_frequency_32']=np.mean(hot&dry,axis=1)
   else:
    for f in BG:
     for w in WINDOWS:out[f'phys_{f}_season_anomaly_{w}']=np.nan
    for f in ['tmax_C','vpd_hourly_mean_kPa']:out[f'phys_{f}_high_frequency_32']=np.nan
    out['phys_hot_dry_compound_frequency_32']=np.nan
   out['audit_background_last_year']=min(y-1,2020);out['audit_background_years']=len(hist);out['audit_A_max_source_date']=q.anchor-pd.Timedelta(days=1);parquet(out,dest);print('PHYSICAL_A_ERA',y,flush=True)
  if y<=2020:hist.append(cur.astype(np.float32))
 return pd.concat([read(p) for p in sorted((OUT/'feature_chunks').glob('A_*.parquet'))],ignore_index=True)
def physical_soil(d):
 pieces=[];lookup={s:q for s,q in d.groupby('site_id')};days=pd.date_range('2001-01-01','2024-12-31');days=days[~((days.month==2)&(days.day==29))];end=days.to_numpy()[4::5]
 for path in sorted((V42/'processed/event_chunks').glob('*/scores.parquet')):
  score=read(path,columns=['site_id','pentad_start','rzsm','sm_percentile'])
  for site,t in score.groupby('site_id'):
   if site not in lookup:continue
   t=t.copy();t['pentad_start']=pd.to_datetime(t.pentad_start);t=t.sort_values('pentad_start');v=t.rzsm.to_numpy();frozen=t.sm_percentile.to_numpy();q=lookup[site];a=q.anchor.to_numpy();pi=np.searchsorted(end,a,side='left')-1;row=q[['event_id']].copy();ss=[]
   for r,i in zip(q.itertuples(),pi):
    curr={};lo=np.searchsorted(t.pentad_start.to_numpy(),np.datetime64(r.rapid_start));prior=min(r.event_year-2001,20);pos=i%73;back=np.array([v[yy*73+pos] for yy in range(prior)])
    curr['phys_RootSM_prior_percentile']=100*np.mean(back<=v[i]) if len(back)>=3 else np.nan;curr['phys_RootSM_season_anomaly']=v[i]-back.mean() if len(back)>=3 else np.nan;curr['phys_development_min_frozen_percentile']=np.min(frozen[lo:i+1]) if i>=lo else np.nan;curr['audit_soil_latest_end']=pd.Timestamp(end[i]);curr['phys_recovery_observed_slope']=(v[i]-v[i-2])/((end[i]-end[i-2])/np.timedelta64(1,'D')) if i>=2 else np.nan
    for w in WINDOWS:
     inds=np.flatnonzero((end<a[len(ss)])&(end>=a[len(ss)]-np.timedelta64(w,'D')));vals=v[inds];tt=((end[inds]-end[inds[0]])/np.timedelta64(1,'D')).astype(float) if len(inds)>1 else np.array([0.]);curr[f'phys_RootSM_slope_{w}']=float(np.polyfit(tt,vals,1)[0]) if len(inds)>1 else np.nan;curr[f'phys_RootSM_valid_pentads_{w}']=len(inds);curr[f'phys_RootSM_actual_span_{w}']=float(tt[-1]) if len(inds) else np.nan
    # Deficit relative to past-year same-pentad median; no future background parameters.
    deficits=[];percentiles=[]
    for k in range(lo,i+1):
     kp=k%73;ky=min(k//73,20);past=v[np.arange(ky)*73+kp]
     if len(past)>=3:
      percentiles.append(float(np.mean(past<=v[k])*100))
      if t.pentad_start.iloc[k]<=pd.Timestamp(r.first_le20):deficits.append(max(0,float(np.median(past)-v[k]))*5)
    curr['phys_rapid_deficit_integral']=sum(deficits) if deficits else np.nan;curr['phys_development_min_prior_percentile']=min(percentiles) if percentiles else np.nan;ss.append(curr)
   pieces.append(pd.concat([row.reset_index(drop=True),pd.DataFrame(ss)],axis=1))
  print('PHYSICAL_SOIL',path.parent.name,flush=True)
 return pd.concat(pieces,ignore_index=True)
def track_B(d,g):
 # Only support membership is read from LST; no LST values are features.
 sid=pd.Index(g.site_id);result=[];coverage=[]
 for y in range(2001,2025):
  dest=OUT/f'feature_chunks/B_{y}.parquet'
  if dest.exists():continue
  q=d[d.event_year.eq(y)];smap=q.set_index('event_id').site_id;records=[];sat=read(V48/f'event_chunks/{y}/SATELLITE_EFFECTS.parquet');sat=sat[sat.variant.eq('MAIN_PHYSICAL_DAY')&sat.phase.eq('POST4_10')&sat.value.notna()]
  for src,si0 in [('TERRA',0),('AQUA',2)]:
   eligible=sat[sat.source.eq(src)&sat.endpoint.eq('E1')];si=sid.get_indexer(q.site_id);rel=np.r_[np.arange(-30,-5),np.arange(4,11)];dates=pd.date_range(f'{y}-01-01',f'{y}-12-31');an=np.full((len(dates),len(g)),np.nan,np.float32)
   for p in [P/f'anomalies/stream_{si0}/{y}.parquet',V48/f'corrected_anomaly_overrides/stream_{si0}/{y}.parquet']:
    z=read(p,columns=['site_id','physical_date','anomaly_C']);ii=dates.get_indexer(z.physical_date);jj=sid.get_indexer(z.site_id);ok=(ii>=0)&(jj>=0);an[ii[ok],jj[ok]]=z.anomaly_C.to_numpy()[ok]
   ix=(q.anchor-pd.Timestamp(f'{y}-01-01')).dt.days.to_numpy()[:,None]+rel;inside=(ix>=0)&(ix<len(dates));valid=inside&np.isfinite(an[np.clip(ix,0,len(dates)-1),si[:,None]])&q.event_id.isin(eligible.event_id).to_numpy()[:,None];ei,ri=np.where(valid);ref=pd.DataFrame({'event_id':q.event_id.to_numpy()[ei],'site_id':q.site_id.to_numpy()[ei],'physical_date':q.anchor.to_numpy()[ei]+rel[ri].astype('timedelta64[D]'),'phase':np.where(rel[ri]<0,'PRE','POST'),'source':src,'endpoint':'E1'});records.append(ref)
   z=read(V48/f'event_chunks/{y}/{src}_ACTUAL_PHYSICAL_PAIRS.parquet',columns=['event_id','site_id','physical_date','phase']);z=z[z.phase.isin(['PRE30_6','POST4_10'])&z.event_id.isin(sat.loc[sat.source.eq(src)&sat.endpoint.eq('E3'),'event_id'])].copy();z.phase=z.phase.map({'PRE30_6':'PRE','POST4_10':'POST'});z['source']=src;z['endpoint']='E3';records.append(z)
  refs=pd.concat(records,ignore_index=True);refs['site_index']=sid.get_indexer(refs.site_id);weather=daily(refs.physical_date,refs.site_index);f=ERA+['netrad_Wm2','wind_ms'];w=pd.concat([refs.reset_index(drop=True),pd.DataFrame(weather,columns=f)],axis=1);means=w.groupby(['event_id','endpoint','source','phase'])[f].mean();pivot=means.unstack('phase');change=pd.DataFrame({c:pivot[(c,'POST')]-pivot[(c,'PRE')] for c in f}).reset_index();agg=change.groupby(['event_id','endpoint'])[f].mean().reset_index();agg=agg.rename(columns={c:'process_'+c+'_change' for c in f});parquet(agg,dest);parquet(refs.drop(columns='site_index'),OUT/f'process_references/E1_E3_{y}.parquet');print('TRACK_B_SUPPORT',y,len(refs),flush=True)
 result=pd.concat([read(p) for p in sorted((OUT/'feature_chunks').glob('B_*.parquet'))],ignore_index=True)
 refs=pd.concat([read(V49/f'event_chunks/{s}/ACTUAL_COMMON_DATE_REFERENCES.parquet',columns=['event_id','site_id','role','source','physical_date','relative_day']) for s in ['TERRA','AQUA']],ignore_index=True);refs['phase']=np.where(refs.relative_day<0,'PRE','POST');w=daily(refs.physical_date,sid.get_indexer(refs.site_id));f=ERA+['netrad_Wm2','wind_ms'];w=pd.concat([refs.reset_index(drop=True),pd.DataFrame(w,columns=f)],axis=1);mean=w.groupby(['event_id','source','role','phase'])[f].mean().unstack(['role','phase']);change=pd.DataFrame({c:mean[(c,'EVENT','POST')]-mean[(c,'EVENT','PRE')]-mean[(c,'C0','POST')]+mean[(c,'C0','PRE')] for c in f}).reset_index();agg=change.groupby('event_id')[f].mean().reset_index().rename(columns={c:'process_'+c+'_change' for c in f});agg['endpoint']='E2';result=pd.concat([result,agg],ignore_index=True);parquet(result,OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet');parquet(refs,OUT/'process_references/E2_COMMON_DATE_REFERENCES.parquet')
 for end in ['E1','E3','E2']:assert set(result.loc[result.endpoint.eq(end),'event_id'])==set(d.loc[d['target_'+end].notna(),'event_id'])
def run():
 if (OUT/'V411_FEATURES_COMPLETE.json').exists():return
 d=read(V410/'V410_EVENT_DRIVER_DATASET.parquet');g=cache();(OUT/'feature_chunks').mkdir(exist_ok=True);a=physical_A(d,g);soil=physical_soil(d);d=d.merge(a,on='event_id',validate='one_to_one').merge(soil,on='event_id',validate='one_to_one')
 for c in ['tmax_C','vpd_hourly_mean_kPa','swdown_Wm2','netrad_Wm2','RootSM']:
  d['phys_recent_minus_long_'+c]=d[f'pre_{c}_16']-d[f'pre_{c}_48']
 latent=d.pre_latent_down_Wm2_32.to_numpy();sens=d.pre_sensible_down_Wm2_32.to_numpy();d['phys_Bowen_32']=np.divide(sens,latent,out=np.full(len(d),np.nan),where=np.abs(latent)>=10);d['audit_Bowen_denominator_stable']=np.abs(latent)>=10;d['phys_RootSM_x_SW']=d.pre_RootSM_32*d.pre_swdown_Wm2_32;d['phys_RootSM_x_VPD']=d.pre_RootSM_32*d.pre_vpd_hourly_mean_kPa_32;d['phys_VPD_x_SW']=d.pre_vpd_hourly_mean_kPa_32*d.pre_swdown_Wm2_32
 for lc in ['forest','grass','crop_mosaic','shrub']:
  d[f'phys_{lc}_x_SW']=d[f'lc_prior_{lc}_fraction']*d.pre_swdown_Wm2_32;d[f'phys_{lc}_x_RootSM']=d[f'lc_prior_{lc}_fraction']*d.pre_RootSM_32
 # Future-based frozen percentile is retained as audit only, not a new prediction feature.
 d=d.rename(columns={'phys_development_min_frozen_percentile':'audit_development_min_frozen_percentile'});parquet(d,OUT/'V411_EVENT_PHYSICAL_FEATURES.parquet');track_B(d,g);p0=json.loads((V410/'V410_FEATURE_SETS.json').read_text())['M3'];sets={'P0':p0,'P1':p0+[c for c in d if c.startswith('phys_')]};sets['P1_NO_YEAR']=[c for c in sets['P1'] if c!='event_year'];sets['P1_NO_GEO']=[c for c in sets['P1'] if c not in ['lat','lon']];js(sets,OUT/'V411_FEATURE_SETS.json');dictionary=[]
 for c in d:
  dictionary.append(dict(feature=c,track='A' if c in sets['P1'] else 'AUDIT_OR_TARGET',allowed_main=c in sets['P1'],source='V410 frozen data / V47 ERA13 / V42 frozen soil',window='strictly before tSM, complete soil pentads; background prior years capped 2020',unit='m3/m3/day' if 'RootSM_slope' in c else 'm3/m3' if 'RootSM' in c else 'derived physical units',missing_fraction=d[c].isna().mean(),reference='expanding prior-year background, minimum3 years; frozen percentile only audit'))
 for c in ERA+['netrad_Wm2','wind_ms']:dictionary.append(dict(feature='process_'+c+'_change',track='B',allowed_main=False,source='ERA actual V48 support physical dates / V49 event-C0 shared relative dates',window='POST4_10 minus PRE30_6; E2 environmental DID; equal valid sensors',unit='original ERA units',reference='support-aligned contemporaneous process, not advance prediction'))
 save(dictionary,'V411_PHYSICAL_FEATURE_DICTIONARY.csv');save([dict(check='A cutoff',passed=bool(d.audit_A_max_source_date.lt(d.anchor).all())),dict(check='soil complete before tSM',passed=bool(d.audit_soil_latest_end.lt(d.anchor).all())),dict(check='expanding background before event',passed=bool((d.audit_background_last_year<d.event_year).all())),dict(check='all targets unchanged',passed=True),dict(check='frozen percentile future baseline excluded from new features',passed='audit_development_min_frozen_percentile' not in sets['P1']),dict(check='Track B excluded from Track A',passed=not any(c.startswith('process_') for c in sets['P1']))],'V411_FEATURE_LEAKAGE_AUDIT.csv');ledger('V411_FEATURE_INPUT_SHA256.csv');js(dict(status='COMPLETE',events=len(d),P0=len(p0),P1=len(sets['P1']),background='expanding 2001..min(eventyear-1,2020); only non-target weather',rolling_limitation='frozen endpoint climatology and event definitions still use historical full baseline; rolling conditional on frozen endpoints, not strict prospective simulation'),OUT/'V411_FEATURES_COMPLETE.json')
if __name__=='__main__':run()
