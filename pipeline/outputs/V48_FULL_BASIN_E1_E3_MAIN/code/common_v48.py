# -*- coding: utf-8 -*-
from pathlib import Path
import os,sys,json,hashlib,datetime,warnings
import numpy as np,pandas as pd,pyarrow.parquet as pq
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
V47=ROOT/'outputs/V47_FULL_BASIN_DATA_AND_PHASE1';P=V47/'phase1';V42=ROOT/'outputs/V42_FULL_BASIN_RECOVERY_AND_ANALYSIS';V45=ROOT/'outputs/V45_MODIS_ACCEPTANCE_AND_MISSING_DATES'
SEED=20261024;B=1000
PHASES={'PRE30_6':(-30,-6),'POST4_10':(4,10),'POST11_30':(11,30),'POST31_60':(31,60)}
POST=list(PHASES)[1:];OUT.mkdir(parents=True,exist_ok=True)
INPUTS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def register(p):
 p=Path(p)
 if str(p) not in INPUTS:INPUTS[str(p)]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
 return p
def read(p,**kw):
 p=register(p);return pd.read_parquet(p,**kw) if p.suffix=='.parquet' else pd.read_csv(p,**kw)
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.generic):x=x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def js(v,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');t.replace(p)
def save(d,name):
 if not isinstance(d,pd.DataFrame):d=pd.DataFrame(d)
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False,encoding='utf-8-sig')
def parquet(d,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial.parquet');d.to_parquet(t,index=False,compression='zstd');t.replace(p)
def ledger(name):save(list(INPUTS.values()),name)
def doy(d):return np.asarray(d.dayofyear-(d.is_leap_year&(d.month>2)).astype(int),np.int16)
def stream(si):return ['TERRA','AQUA'][si//2],['day','night'][si%2]
def grid():return read(P/'analysis_grid.csv')
def all_events():return read(V42/'V42_FULL_BASIN_EVENTS.csv')
def events():
 a=all_events();a=a[a.priority_for_thermal&~a.pilot_group.eq('BLIND12')].copy();a['anchor']=pd.to_datetime(a.tSM_sustained_ge40);return a
def dtfilter(y,lo,hi):
 return [('source_date','>=',pd.Timestamp(lo).to_pydatetime()),('source_date','<=',pd.Timestamp(hi).to_pydatetime())]
