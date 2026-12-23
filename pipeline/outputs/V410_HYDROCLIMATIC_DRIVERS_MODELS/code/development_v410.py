from common_v410 import *
import rasterio
FIELDS=['t2m_C','precip_mm','swdown_Wm2','vpd_hourly_mean_kPa']
def run():
 if (OUT/'V410_DEVELOPMENT_COMPLETE.json').exists():return
 d=read(OUT/'V410_EVENT_DRIVER_DATASET.parquet');parquet(d,OUT/'V410_EVENT_DRIVER_BASE_CHECKPOINT.parquet');g=read(P/'analysis_grid.csv');manifest=read(V47/'V47_ALL_DATASET_MANIFEST.csv');site=pd.Index(g.site_id);pieces=[]
 def era(y):
  row=manifest[manifest['product'].eq('ERA_DAILY13')&manifest.year.eq(y)].iloc[0];path=reg(row.path)
  with rasterio.Env(GDAL_CACHEMAX=512<<20),rasterio.open(path) as ds:
   rr,cc=rasterio.transform.rowcol(ds.transform,g.lon,g.lat);names=list(ds.descriptions);ix=[i+1 for i,n in enumerate(names) if n.split('_',1)[1] in FIELDS];a=ds.read(ix)[:,rr,cc];a[a==ds.nodata]=np.nan
  return pd.date_range(f'{y}-01-01',f'{y}-12-31'),a.reshape(-1,4,len(g))
 for y,q in d.groupby('event_year'):
  dest=OUT/f'feature_chunks/development_{y}.parquet'
  if dest.exists():continue
  dt,a=era(y)
  if y>2001:
   pt,pa=era(y-1);dt=pt.append(dt);a=np.concatenate([pa,a])
  si=site.get_indexer(q.site_id);out=q[['event_id']].copy();end=dt.searchsorted(q.anchor);onset=dt.searchsorted(q.rapid_start);before=dt.searchsorted(q.rapid_start-pd.Timedelta(days=16));out['audit_dev_environment_start']=q.rapid_start;out['audit_dev_environment_end']=q.anchor-pd.Timedelta(days=1);out['audit_before_onset_start']=q.rapid_start-pd.Timedelta(days=16);out['audit_before_onset_end']=q.rapid_start-pd.Timedelta(days=1)
  for k,f in enumerate(FIELDS):
   v=a[:,k];ok=np.isfinite(v);s=np.vstack([np.zeros(len(g)),np.where(ok,v,0).cumsum(axis=0,dtype=float)]);n=np.vstack([np.zeros(len(g)),ok.cumsum(axis=0)])
   for name,lo,hi in [('before_onset',before,onset),('during',onset,end)]:
    nn=n[hi,si]-n[lo,si];vv=s[hi,si]-s[lo,si];val=vv if f=='precip_mm' else np.divide(vv,nn,out=np.full(len(q),np.nan),where=nn>0);val[nn==0]=np.nan;out[f'dev_{name}_{f}']=val;out[f'audit_dev_{name}_{f}_valid_days']=nn
  parquet(out,dest);print('DEVELOPMENT_ERA',y,flush=True)
 ext=pd.concat([read(p) for p in sorted((OUT/'feature_chunks').glob('development_*.parquet'))],ignore_index=True);d=d.merge(ext,on='event_id',validate='one_to_one');soil=[];lookup={s:q for s,q in d.groupby('site_id')};days=pd.date_range('2001-01-01','2024-12-31');days=days[~((days.month==2)&(days.day==29))];ends=days.to_numpy()[4::5]
 for path in sorted((V42/'processed/event_chunks').glob('*/scores.parquet')):
  t=read(path,columns=['site_id','pentad_start','rzsm'])
  for s,ss in t.groupby('site_id'):
   if s not in lookup:continue
   q=lookup[s];v=np.repeat(ss.sort_values('pentad_start').rzsm.to_numpy(),5);pfx=np.r_[0,v.cumsum()];stop=(np.searchsorted(ends,q.anchor.to_numpy(),side='left'))*5;on=days.searchsorted(q.rapid_start);be=days.searchsorted(q.rapid_start-pd.Timedelta(days=16));onstop=np.searchsorted(ends,q.rapid_start.to_numpy(),side='left')*5
   out=q[['event_id']].copy()
   for name,lo,hi in [('during',on,stop),('before_onset',be,onstop)]:
    n=np.maximum(hi-lo,0);out[f'dev_{name}_RootSM']=np.divide(pfx[hi]-pfx[lo],n,out=np.full(len(q),np.nan),where=n>0);out[f'audit_dev_{name}_RootSM_proxy_days']=n
   out['dev_during_RootSM_min']=[float(v[l:h].min()) if h>l else np.nan for l,h in zip(on,stop)];soil.append(out)
 d=d.merge(pd.concat(soil),on='event_id',validate='one_to_one');parquet(d,OUT/'V410_EVENT_DRIVER_DATASET.parquet');js(get_feature_sets(d),OUT/'V410_FEATURE_SETS.json');ledger('V410_DEVELOPMENT_INPUT_SHA256.csv');js({'status':'COMPLETE','event_count':len(d),'daily_windows':'before onset 16d; onset through tSM-1','soil':'completed frozen pentads only'},OUT/'V410_DEVELOPMENT_COMPLETE.json')
if __name__=='__main__':run()
