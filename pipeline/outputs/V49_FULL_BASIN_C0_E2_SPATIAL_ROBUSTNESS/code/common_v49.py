# -*- coding: utf-8 -*-
from pathlib import Path
import sys,json,hashlib,datetime,os
import numpy as np,pandas as pd,pyarrow.parquet as pq
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1];V48=ROOT/'outputs/V48_FULL_BASIN_E1_E3_MAIN';V47=ROOT/'outputs/V47_FULL_BASIN_DATA_AND_PHASE1';P=V47/'phase1';V42=ROOT/'outputs/V42_FULL_BASIN_RECOVERY_AND_ANALYSIS'
OUT.mkdir(exist_ok=True,parents=True);SEED=20261024;B=1000;REL=np.arange(-30,11);INPUTS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def reg(p):
 p=Path(p)
 if str(p) not in INPUTS:INPUTS[str(p)]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
 return p
def read(p,**kw):
 p=reg(p);return pd.read_parquet(p,**kw) if p.suffix=='.parquet' else pd.read_csv(p,**kw)
def clean(a):
 if isinstance(a,dict):return {str(k):clean(v) for k,v in a.items()}
 if isinstance(a,(list,tuple)):return [clean(v) for v in a]
 if isinstance(a,np.generic):a=a.item()
 if isinstance(a,float) and not np.isfinite(a):return None
 return a
def js(a,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(clean(a),ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8');t.replace(p)
def save(a,name):
 if not isinstance(a,pd.DataFrame):a=pd.DataFrame(a)
 p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True);a.to_csv(p,index=False,encoding='utf-8-sig')
def parquet(a,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.partial.parquet');a.to_parquet(t,index=False,compression='zstd');t.replace(p)
def ledger(name):save(list(INPUTS.values()),name)
def grid():return read(P/'analysis_grid.csv')
def load_corrected(src,per,lo,hi,sid):
 off=int(src=='AQUA' and per=='night');si=(src=='AQUA')*2+(per=='night');dates=pd.date_range(lo,hi);a=np.full((len(dates),len(sid)),np.nan,np.float32);slo=lo-pd.Timedelta(days=off);shi=hi-pd.Timedelta(days=off)
 for y in range(max(2001,slo.year),min(2025,shi.year)+1):
  filt=[('source_date','>=',slo.to_pydatetime()),('source_date','<=',shi.to_pydatetime())]
  for path,corrected in [(P/f'anomalies/stream_{si}/{y}.parquet',False),(V48/f'corrected_anomaly_overrides/stream_{si}/{y}.parquet',True)]:
   assert path.exists(),'Missing mandatory V48 correction overlay '+str(path)
   z=read(path,columns=['site_id','source_date','physical_date','anomaly_C'],filters=filt);assert ((z.physical_date-z.source_date)==pd.Timedelta(days=off)).all();i=dates.get_indexer(z.physical_date);j=sid.get_indexer(z.site_id);assert (i>=0).all() and (j>=0).all();a[i,j]=z.anomaly_C
 return dates,a
def combine(d):
 q=d[d.value.notna()];keys=['event_id','site_id','year','endpoint','analysis'];a=q.groupby(keys).value.mean().reset_index();a['n_sensors']=q.groupby(keys).source.nunique().to_numpy();a['source']='ALL_SENSORS_EVENT_EQUAL';return a
def bootstrap(a,block='site_id',save_draw=None):
 q=a[a.value.notna()].drop_duplicates('event_id');s=q.groupby(block).value.agg(['sum','count']);n=len(s)
 r=dict(estimate=q.value.mean(),n_events=len(q),n_sites=q.site_id.nunique(),n_clusters=n,B=B,seed=SEED,event_positive_fraction=q.value.gt(0).mean(),event_negative_fraction=q.value.lt(0).mean())
 if n<5:r.update(ci_low=np.nan,ci_high=np.nan,status='INSUFFICIENT_CLUSTERS');return r
 rng=np.random.default_rng(SEED);initial=rng.bit_generator.state;ix=rng.integers(0,n,(B,n));draw=s['sum'].to_numpy()[ix].sum(axis=1)/s['count'].to_numpy()[ix].sum(axis=1);lo,hi=np.quantile(draw,[.025,.975]);r.update(ci_low=lo,ci_high=hi,bootstrap_se=draw.std(ddof=1),status='ESTIMATED_NOMINAL95')
 if save_draw is not None:np.savez_compressed(save_draw,cluster_ids=s.index.to_numpy(dtype='U80'),cluster_indices=ix.astype(np.int32),estimates=draw);js(dict(before=initial,after=rng.bit_generator.state),Path(str(save_draw)+'.random_state.json'))
 return r
