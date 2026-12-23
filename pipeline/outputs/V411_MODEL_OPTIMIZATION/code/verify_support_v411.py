# coding: utf-8
from common_v411 import *
from features_v411 import daily,ERA
def run():
 if (OUT/'V411_SUPPORT_VERIFIED.json').exists():return
 assert (OUT/'V411_FEATURES_COMPLETE.json').exists();d=read(OUT/'V411_EVENT_PHYSICAL_FEATURES.parquet');g=read(P/'analysis_grid.csv');sid=pd.Index(g.site_id);refs=[];expected=[]
 for y in range(2001,2025):
  r=read(OUT/f'process_references/E1_E3_{y}.parquet');sat=read(V48/f'event_chunks/{y}/SATELLITE_EFFECTS.parquet');sat=sat[sat.variant.eq('MAIN_PHYSICAL_DAY')&sat.phase.eq('POST4_10')&sat.value.notna()]
  # Correctly include cross-calendar-year support. The initial yearly array did not include January 1.
  e=d[d.event_year.eq(y)&d.anchor.dt.strftime('%m-%d').gt('12-21')]
  extra=[]
  if len(e):
   for src,stream in [('TERRA',0),('AQUA',2)]:
    z=read(P/f'anomalies/stream_{stream}/{y+1}.parquet',columns=['site_id','physical_date','anomaly_C']);patch=read(V48/f'corrected_anomaly_overrides/stream_{stream}/{y+1}.parquet',columns=['site_id','physical_date','anomaly_C']);z=pd.concat([z,patch]).drop_duplicates(['site_id','physical_date'],keep='last');z=z[z.physical_date.le(pd.Timestamp(f'{y+1}-01-10'))&z.anomaly_C.notna()]
    for a in e.itertuples():
     if not ((sat.event_id==a.event_id)&sat.source.eq(src)&sat.endpoint.eq('E1')).any():continue
     zz=z[z.site_id.eq(a.site_id)&z.physical_date.between(a.anchor+pd.Timedelta(days=4),a.anchor+pd.Timedelta(days=10))]
     for dt in zz.physical_date:extra.append(dict(event_id=a.event_id,site_id=a.site_id,physical_date=dt,phase='POST',source=src,endpoint='E1'))
  if extra:r=pd.concat([r,pd.DataFrame(extra)],ignore_index=True).drop_duplicates(['event_id','source','endpoint','phase','physical_date']);parquet(r,OUT/f'process_references/E1_E3_{y}.parquet')
  refs.append(r)
  for row in sat.itertuples():
   expected.extend([dict(event_id=row.event_id,source=row.source,endpoint=row.endpoint,phase='PRE',n_expected=row.n_pre),dict(event_id=row.event_id,source=row.source,endpoint=row.endpoint,phase='POST',n_expected=row.n_post)])
 r=pd.concat(refs,ignore_index=True);actual=r.groupby(['event_id','source','endpoint','phase']).size().rename('n_actual').reset_index();check=pd.DataFrame(expected).merge(actual,on=['event_id','source','endpoint','phase'],how='left',validate='one_to_one');assert check.n_actual.eq(check.n_expected).all();save(check,'V411_TRACK_B_ACTUAL_DATE_COUNT_VERIFICATION.csv');si=sid.get_indexer(r.site_id);wx=daily(r.physical_date,si);fields=ERA+['netrad_Wm2','wind_ms'];w=pd.concat([r.reset_index(drop=True),pd.DataFrame(wx,columns=fields)],axis=1);avg=w.groupby(['event_id','endpoint','source','phase'])[fields].mean().unstack('phase');delta=pd.DataFrame({c:avg[(c,'POST')]-avg[(c,'PRE')] for c in fields}).reset_index();agg=delta.groupby(['event_id','endpoint'])[fields].mean().reset_index().rename(columns={c:'process_'+c+'_change' for c in fields});old=read(OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet');parquet(pd.concat([agg,old[old.endpoint.eq('E2')]],ignore_index=True),OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet')
 # Verify E2 arms share the SAME relative dates in each phase/sensor.
 r=read(OUT/'process_references/E2_COMMON_DATE_REFERENCES.parquet');a=r[r.role.eq('EVENT')];b=r[r.role.eq('C0')];assert set(zip(a.event_id,a.source,a.relative_day))==set(zip(b.event_id,b.source,b.relative_day))
 # Contemporaneous root-zone state is explicitly a frozen pentad-derived proxy, B only.
 roots=np.full((1752,len(g)),np.nan,np.float32)
 for path in sorted((V42/'processed/event_chunks').glob('*/scores.parquet')):
  z=read(path,columns=['site_id','pentad_start','rzsm'])
  for site,ss in z.groupby('site_id'):
   jj=sid.get_indexer([site])[0]
   if jj>=0:roots[:,jj]=ss.sort_values('pentad_start').rzsm.to_numpy()
 def root_values(ref):
  dt=pd.DatetimeIndex(ref.physical_date);doy=dt.dayofyear.to_numpy()-(dt.is_leap_year&(dt.month>2)).astype(int)-1;ii=(dt.year.to_numpy()-2001)*73+doy//5;jj=sid.get_indexer(ref.site_id);return roots[ii,jj]
 rr=pd.concat(refs,ignore_index=True);rr['RootSM']=root_values(rr);p=rr.groupby(['event_id','endpoint','source','phase']).RootSM.mean().unstack('phase');x=(p.POST-p.PRE).groupby(['event_id','endpoint']).mean().rename('process_RootSM_change').reset_index();r['RootSM']=root_values(r);p=r.groupby(['event_id','source','role','phase']).RootSM.mean().unstack(['role','phase']);x2=(p[('EVENT','POST')]-p[('EVENT','PRE')]-p[('C0','POST')]+p[('C0','PRE')]).groupby('event_id').mean().rename('process_RootSM_change').reset_index();x2['endpoint']='E2';final=read(OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet').merge(pd.concat([x,x2],ignore_index=True),on=['event_id','endpoint'],validate='one_to_one');parquet(final,OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet');dic=read(OUT/'V411_PHYSICAL_FEATURE_DICTIONARY.csv');save(pd.concat([dic,pd.DataFrame([dict(feature='process_RootSM_change',track='B',allowed_main=False,source='V42 frozen root-zone soil pentads',window='actual LST support-date pentad proxies; E2 event-C0 DID',unit='m3/m3',reference='retrospective contemporaneous pentad proxy, not independent daily soil observation')])],ignore_index=True),'V411_PHYSICAL_FEATURE_DICTIONARY.csv')
 js(dict(status='COMPLETE',E1_E3_reference_rows=len(w),support_checks=len(check),E2_same_relative_days=True,cross_year_support_corrected=True,TrackB_ERA_dates='exact actual endpoint support, no LST values as predictors',TrackB_RootSM='contemporaneous frozen pentad proxy, retrospective only'),OUT/'V411_SUPPORT_VERIFIED.json');ledger('V411_SUPPORT_VERIFY_INPUT_SHA256.csv');print('SUPPORT_VERIFIED',len(check),flush=True)
if __name__=='__main__':run()
