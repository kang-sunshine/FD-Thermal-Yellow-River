# -*- coding: utf-8 -*-
from pathlib import Path
import re,json,hashlib,datetime,sys
import numpy as np,pandas as pd,rasterio
from rasterio.windows import Window
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
V45=ROOT/'outputs/V45_MODIS_ACCEPTANCE_AND_MISSING_DATES';V441=ROOT/'outputs/V441_MODIS_ANNUAL_2003_QC';V42=ROOT/'outputs/V42_FULL_BASIN_RECOVERY_AND_ANALYSIS'
LST_FIELDS=['candidate_lst_C','native_strict_lst_C','candidate_strict_fraction','recovered_QA0_fraction','candidate_local_solar_hour']
EXTRA_FIELDS=['lst_pixel_valid_fraction','viewtime_pixel_valid_fraction','native_QC_present_fraction','native_strict_fraction','strict_from_repair_fraction']
ERA_FIELDS=['t2m_C','td2m_C','tmax_C','tmin_C','precip_mm','u10_ms','v10_ms','swdown_Wm2','netSW_Wm2','netLW_Wm2','latent_down_Wm2','sensible_down_Wm2','vpd_hourly_mean_kPa']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def js(a,name):
 p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(a,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def save(a,name):
 if not isinstance(a,pd.DataFrame):a=pd.DataFrame(a)
 p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True);a.to_csv(p,index=False,encoding='utf-8-sig')
def grid():return pd.read_csv(V42/'V42_FULL_BASIN_GRID_MANIFEST.csv')
def meta(product):return next(r for r in json.loads((OUT/'V461_RASTER_METADATA.json').read_text(encoding='utf-8')) if product in r['name'])
def safe_windows(mask):
 r=0;h,w=mask.shape
 while r<h:
  if mask[r].all():
   e=r+1
   while e<h and mask[e].all():e+=1
   yield Window(0,r,w,e-r);r=e
  else:
   c=0
   while c<w:
    if not mask[r,c]:c+=1;continue
    e=c+1
    while e<w and mask[r,e]:e+=1
    yield Window(c,r,e-c,1);c=e
   r+=1
def coords(ds):
 g=grid();rr,cc=rasterio.transform.rowcol(ds.transform,g.lon.to_numpy(),g.lat.to_numpy());g['r']=rr;g['c']=cc;g['inside']=(g.r>=0)&(g.r<ds.height)&(g.c>=0)&(g.c<ds.width);return g
def read_basin(ds,bands,exclude_blind=True):
 g=coords(ds);mask=np.zeros((ds.height,ds.width),bool);keep=g.inside&(~g.pilot_group.eq('BLIND12') if exclude_blind else True);mask[g.loc[keep,'r'],g.loc[keep,'c']]=True;guard=np.ones(mask.shape,bool)
 if exclude_blind:
  b=g[g.inside&g.pilot_group.eq('BLIND12')];guard[b.r,b.c]=False
 flat=np.flatnonzero(mask.ravel());values=np.empty((len(bands),len(flat)),np.float32);written=np.zeros(len(flat),bool)
 for w in safe_windows(guard):
  rr=np.arange(int(w.row_off),int(w.row_off+w.height));cc=np.arange(int(w.col_off),int(w.col_off+w.width));x=(rr[:,None]*ds.width+cc).ravel();sel=mask.ravel()[x]
  if not sel.any():continue
  ix=np.searchsorted(flat,x[sel]);assert not written[ix].any() and guard.ravel()[x].all();values[:,ix]=ds.read(bands,window=w).reshape(len(bands),-1)[:,sel];written[ix]=True
 assert written.all();s=g[keep].sort_values(['r','c']);assert np.array_equal(s.r.to_numpy()*ds.width+s.c.to_numpy(),flat);return values,s
def stats(z):
 z=np.asarray(z);z=z[np.isfinite(z)]
 if len(z)==0:return dict(n=0,mean=np.nan,min=np.nan,max=np.nan,P1=np.nan,P5=np.nan,P50=np.nan,P95=np.nan,P99=np.nan)
 p=np.percentile(z,[1,5,50,95,99]);return dict(n=len(z),mean=float(z.mean(dtype=float)),min=float(z.min()),max=float(z.max()),P1=float(p[0]),P5=float(p[1]),P50=float(p[2]),P95=float(p[3]),P99=float(p[4]))
def decode(v,nodata):
 v=v.astype(float);v[(v==nodata)|~np.isfinite(v)]=np.nan;return v
def parse_modis(ds,fields,product):
 pat=re.compile(r'^(?:(\d+)_)?(\d{4}_\d{2}_\d{2})_(day|night)_('+'|'.join(fields)+r')(?:_(\d+))?$');rows=[]
 for i,name in enumerate(ds.descriptions,1):
  m=pat.match(name or '')
  if not m:raise RuntimeError('Unrecognized MODIS band '+str(name))
  prefix,date,period,field,suffix=m.groups();d=pd.Timestamp(date.replace('_','-'));rows.append(dict(product=product,band=i,description=name,merge_prefix=prefix or '',name_suffix=suffix or '',source_date=d.strftime('%Y-%m-%d'),month=d.month,period=period,field=field))
 a=pd.DataFrame(rows);assert len(a)%10==0 and a.description.is_unique;blockdates=[]
 for lo in range(0,len(a),10):
  b=a.iloc[lo:lo+10];assert b.source_date.nunique()==1 and list(b[['period','field']].itertuples(index=False,name=None))==[(p,f) for p in ['day','night'] for f in fields];blockdates.append(pd.Timestamp(b.source_date.iloc[0]))
 resets=np.flatnonzero(np.diff(np.array(blockdates,dtype='datetime64[D]')).astype('timedelta64[D]').astype(int)<0)+1;assert len(resets)==1;cut=int(resets[0]);assert all(blockdates[i]<blockdates[i+1] for l,h in [(0,cut),(cut,len(blockdates))] for i in range(l,h-1));a['source']=np.where(np.arange(len(a))<cut*10,'TERRA','AQUA');a['platform_rule']='verifiedGEE Terra.toBands then addBands(Aqua);date reset,not suffix';return a
def parse_era(ds):
 rows=[]
 for i,n in enumerate(ds.descriptions,1):
  m=re.fullmatch(r'(\d{8})_('+'|'.join(ERA_FIELDS)+')',n or '')
  if not m:raise RuntimeError('Unrecognized ERA band '+str(n))
  date,field=m.groups();d=pd.Timestamp(date);rows.append(dict(product='ERA13',band=i,description=n,source_date=d.strftime('%Y-%m-%d'),month=d.month,field=field,source='ERA5_LAND',period='UTC_DAY'))
 a=pd.DataFrame(rows);assert a.description.is_unique and list(a[['source_date','field']].itertuples(index=False,name=None))==[(d.strftime('%Y-%m-%d'),f) for d in pd.date_range('2003-01-01','2003-12-31') for f in ERA_FIELDS];return a
