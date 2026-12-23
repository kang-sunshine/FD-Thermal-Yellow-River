# -*- coding: utf-8 -*-
from pathlib import Path
import os,sys,json,hashlib,datetime,warnings
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np,pandas as pd,pyarrow.parquet as pq
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1];V47=ROOT/'outputs/V47_FULL_BASIN_DATA_AND_PHASE1';V48=ROOT/'outputs/V48_FULL_BASIN_E1_E3_MAIN';V49=ROOT/'outputs/V49_FULL_BASIN_C0_E2_SPATIAL_ROBUSTNESS';V42=ROOT/'outputs/V42_FULL_BASIN_RECOVERY_AND_ANALYSIS';P=V47/'phase1'
OUT.mkdir(exist_ok=True,parents=True);SEED=20261024;INPUTS={};WINDOWS=[16,32,48]
V410=ROOT/'outputs/V410_HYDROCLIMATIC_DRIVERS_MODELS'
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
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(clean(a),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');t.replace(p)
def save(a,name):
 if not isinstance(a,pd.DataFrame):a=pd.DataFrame(a)
 p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True);a.to_csv(p,index=False,encoding='utf-8-sig')
def parquet(a,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.partial.parquet');a.to_parquet(t,index=False,compression='zstd');t.replace(p)
def ledger(name):save(list(INPUTS.values()),name)
def runtime():
 import lightgbm
 return lightgbm
def get_feature_sets(d):
 m0=['event_year','season_sin','season_cos','lon','lat'];m1=m0+[c for c in d if c.startswith('pre_')];m2=m1+[c for c in d if c.startswith('dev_') or c.startswith('state_')];m3=m2+[c for c in d if c.startswith('lc_prior_')]
 return {'M0':m0,'M1':m1,'M2':m2,'M3':m3}
def feature_group(c):
 if c.startswith('lc_prior_'):return 'landcover'
 if 'RootSM' in c:return 'soil_moisture'
 if 'vpd' in c:return 'atmospheric_dryness'
 if 'precip' in c:return 'precipitation'
 if any(k in c for k in ['swdown','netSW','netLW','netrad']):return 'radiation'
 if any(k in c for k in ['latent','sensible','wind']):return 'energy_flux_and_wind'
 if any(k in c for k in ['t2m','td2m','tmax','tmin']):return 'temperature'
 if c.startswith('dev_') or c.startswith('state_'):return 'development_and_known_state'
 if c.startswith('pre_'):return 'temperature'
 return 'season_and_geography'

