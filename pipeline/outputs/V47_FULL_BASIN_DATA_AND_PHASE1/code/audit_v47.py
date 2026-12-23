from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from receive_v47 import *
import sys,os,traceback
import numpy as np,pandas as pd,rasterio
V42=ROOT/'outputs/V42_FULL_BASIN_RECOVERY_AND_ANALYSIS';V45=ROOT/'outputs/V45_MODIS_ACCEPTANCE_AND_MISSING_DATES';V461=ROOT/'outputs/V461_SMOKE_2003_QC'
sys.path.insert(0,str(V461/'code'))
import common_v461 as old
old.OUT=OUT;old.ROOT=ROOT;old.V42=V42
L=old.LST_FIELDS;E=old.EXTRA_FIELDS;ERA=old.ERA_FIELDS
def js(x,p):
 tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8');tmp.replace(p)
def classify(n):
 if 'LST_WINTER' in n:return 'LST_WINTER'
 if 'QC_EXTRA' in n:return 'QC_EXTRA'
 if 'MCD12Q1' in n:return 'LANDCOVER'
 if '2025' in n and 'LST' in n:return 'LST_2025_BUFFER'
 if '2025' in n and 'ERA' in n:return 'ERA_2025_BUFFER'
 if 'ERA' in n and ('DAILY' in n or 'MET' in n):return 'ERA_DAILY13'
 if 'FDV441' in n:return 'LST_MAIN'
 if 'V40_ERA5_NATIVE' in n or 'V42_ERA5_NATIVE' in n:return 'HYDRO'
 return 'OTHER'
def manifest():
 rows=[];hashby={r['path']:r['sha256'] for r in json.loads(json.dumps(pd.read_csv(OUT/'V47_ZIP_MEMBERS.csv').to_dict('records')))}
 for p in ROOT.rglob('*.tif'):
  if '.runtime' in p.parts:continue
  prod=classify(p.name);y=re.search(r'(?:_|^)(20\d{2})(?:_|\.|\()',p.name)
  if prod=='LANDCOVER':y=None
  rows.append(dict(path=str(p),name=p.name,product=prod,year=int(y.group(1)) if y else 0,bytes=p.stat().st_size,sha256=hashby.get(str(p),'')))
 for r in rows:
  if r['product']!='OTHER' and not r['sha256']:r['sha256']=sha(r['path'])
 seen={}
 for r in rows:r['duplicate_of']=seen.get(r['sha256'],'') if r['sha256'] else '';seen.setdefault(r['sha256'],r['path'])
 save(rows,'V47_ALL_DATASET_MANIFEST.csv');return pd.DataFrame(rows)
def parse(ds,fields,prod,y):
 if prod.startswith('ERA'):
  out=[]
  for b,n in enumerate(ds.descriptions,1):
   m=re.fullmatch(r'(\d{8})_('+'|'.join(ERA)+')',n or '')
   if not m:raise ValueError('Unrecognized ERA description '+str(n))
   out.append(dict(band=b,source_date=pd.Timestamp(m[1]).strftime('%Y-%m-%d'),field=m[2],source='ERA5_LAND',period='UTC_DAY'))
  a=pd.DataFrame(out);end=f'{y}-02-28' if y==2025 else f'{y}-12-31'
  assert list(a[['source_date','field']].itertuples(index=False,name=None))==[(d.strftime('%Y-%m-%d'),f) for d in pd.date_range(f'{y}-01-01',end) for f in ERA]
  return a
 # Use the frozen V4.5 parser, including 2001 Terra-only exception and winter merge prefixes.
 pat=re.compile(r'^(?:(\d+)_)?(\d{4}_\d{2}_\d{2})_(day|night)_('+'|'.join(fields)+r')(?:_(\d+))?$');out=[]
 for b,n in enumerate(ds.descriptions,1):
  m=pat.fullmatch(n or '')
  if not m:raise ValueError('Unrecognized MODIS description '+str(n))
  out.append(dict(band=b,description=n,source_date=m[2].replace('_','-'),period=m[3],field=m[4]))
 a=pd.DataFrame(out);assert len(a)%10==0;dates=[]
 for lo in range(0,len(a),10):
  q=a.iloc[lo:lo+10];assert q.source_date.nunique()==1 and list(q[['period','field']].itertuples(index=False,name=None))==[(p,f) for p in ['day','night'] for f in fields];dates.append(pd.Timestamp(q.source_date.iloc[0]))
 resets=np.flatnonzero(np.diff(np.array(dates,dtype='datetime64[D]')).astype('timedelta64[D]').astype(int)<0)+1
 if y==2001:assert len(resets)==0;cut=len(dates)
 else:assert len(resets)==1;cut=int(resets[0])
 for lo,hi in [(0,cut),(cut,len(dates))]:assert all(dates[i]<dates[i+1] for i in range(lo,hi-1))
 a['source']=np.where(np.arange(len(a))<cut*10,'TERRA','AQUA');assert not a.duplicated(['source','source_date','period','field']).any()
 dt=pd.to_datetime(a.source_date);assert (dt.dt.year==y).all();assert (dt[a.source.eq('AQUA')]>=pd.Timestamp('2002-07-04')).all()
 allowed=[1,2,11,12] if prod=='LST_WINTER' else [1,2] if prod=='LST_2025_BUFFER' else list(range(3,11));assert dt.dt.month.isin(allowed).all()
 return a
def qc(r,mainpaths):
 prod=r['product'];y=int(r['year']);dest=OUT/'qc_chunks'/f'{prod}_{y}';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
 print('QC_START',prod,y,flush=True);ranges=[];support=[];relations=[]
 with rasterio.Env(GDAL_CACHEMAX=1536<<20),rasterio.open(r['path']) as ds:
  assert ds.crs.to_epsg()==4326 and set(ds.dtypes)=={'float32'} and ds.nodata==-9999
  assert ds.width==237 and ds.height==99 and np.allclose(list(ds.transform)[:6],[.1,0,95.75,0,-.1,41.95],atol=1e-10,rtol=0)
  g=old.coords(ds);assert g.inside.all();xx,yy=rasterio.transform.xy(ds.transform,g.r,g.c);assert max(np.max(abs(np.array(xx)-g.lon)),np.max(abs(np.array(yy)-g.lat)))<1e-8
  fields=ERA if prod.startswith('ERA') else E if prod=='QC_EXTRA' else L
  if prod=='LANDCOVER':return land(ds,dest,r)
  bm=parse(ds,fields,prod,y);bm.to_csv(dest/'bands.csv',index=False)
  # One annual product at a time, spatial windows avoid sealed LST labels.
  # Pixel-interleaved TIFFs require a full block decode even for one selected band.
  v,sites=old.read_basin(ds,list(range(1,ds.count+1)),exclude_blind=not prod.startswith('ERA'));v[v==ds.nodata]=np.nan
  for a in bm.itertuples():
   z=v[a.band-1];z=z[np.isfinite(z)];f=a.field;bad=0
   if 'fraction' in f:bad=int(((z<0)|(z>1)).sum())
   elif f.endswith('lst_C') or f in ERA[:4]:bad=int(((z< -100)|(z>100)).sum())
   elif f.endswith('hour'):bad=int(((z<0)|(z>24)).sum())
   elif f=='vpd_hourly_mean_kPa':bad=int(((z<0)|(z>20)).sum())
   elif f=='precip_mm':bad=int(((z<-.01)|(z>2000)).sum())
   elif f in ['u10_ms','v10_ms']:bad=int((abs(z)>150).sum())
   else:bad=int((abs(z)>2000).sum())
   ranges.append(dict(product=prod,year=y,band=a.band,source=a.source,source_date=a.source_date,period=a.period,field=f,n_sites=len(sites),n_valid=len(z),n_inf=int(np.isinf(v[a.band-1]).sum()),min=float(z.min()) if len(z) else None,max=float(z.max()) if len(z) else None,mean=float(z.mean(dtype=float)) if len(z) else None,p01=float(np.percentile(z,1)) if len(z) else None,p50=float(np.percentile(z,50)) if len(z) else None,p99=float(np.percentile(z,99)) if len(z) else None,negative_n=int((z<0).sum()),flags=bad))
  if not prod.startswith('ERA'):
   for (src,per),q in bm.groupby(['source','period']):
    ix={f:q[q.field.eq(f)].sort_values('source_date').band.to_numpy()-1 for f in fields};x={f:v[ix[f]] for f in fields}
    if fields==L:
     C,N,F,R,T=[x[f] for f in L];eligible=np.isfinite(C)&np.isfinite(F)&(F>=.5)&np.isfinite(T)&(T>=0)&(T<=24)
     bad=int(((np.isfinite(N)&~np.isfinite(C))|(np.isfinite(C)&(~np.isfinite(F)|(F<=0)))|(np.isfinite(R)&np.isfinite(F)&(R>F+1e-6))).sum())
     support.append(dict(product=prod,year=y,source=src,period=per,source_dates=q.source_date.nunique(),sites=len(sites),QA50_n=int(eligible.sum()),native_valid_n=int(np.isfinite(N).sum()),recovery_positive_n=int((eligible&np.isfinite(R)&(R>0)).sum()),relationship_flags=bad))
    else:
     with rasterio.open(mainpaths[y]) as main:
      mb=parse(main,L,'LST_MAIN',y);mq=mb[mb.source.eq(src)&mb.period.eq(per)];assert sorted(mq.source_date.unique())==sorted(q.source_date.unique())
      for f in ['candidate_strict_fraction','recovered_QA0_fraction']:
       b=mq[mq.field.eq(f)].sort_values('source_date').band.to_list();z,sg=old.read_basin(main,b);assert np.array_equal(sg.site_id,sites.site_id);z[z==main.nodata]=np.nan;x[f]=z
     defs=[('native_le_candidate','native_strict_fraction','candidate_strict_fraction'),('repair_le_recovered','strict_from_repair_fraction','recovered_QA0_fraction'),('recovered_le_lst','recovered_QA0_fraction','lst_pixel_valid_fraction'),('recovered_le_time','recovered_QA0_fraction','viewtime_pixel_valid_fraction'),('native_le_QC','native_strict_fraction','native_QC_present_fraction'),('decomposition','candidate_strict_fraction',None)]
     for name,left,right in defs:
      l=x[left];rr=x[right] if right else x['native_strict_fraction']+x['strict_from_repair_fraction'];ok=np.isfinite(l)&np.isfinite(rr);diff=l-rr;bad=ok&((abs(diff)>1e-5) if right is None else (diff>1e-5));mask=int((np.isfinite(l)!=np.isfinite(rr)).sum());relations.append(dict(year=y,source=src,period=per,relationship=name,n_compared=int(ok.sum()),violations=int(bad.sum()),mask_disagreement=mask,max_abs_residual=float(abs(diff[ok]).max()) if ok.any() else None,status='FAIL' if bad.any() or mask else 'PASS'))
  else:
   by={f:v[bm[bm.field.eq(f)].band.to_numpy()-1] for f in ERA};bad=int(((by['tmin_C']>by['t2m_C']+1e-5)|(by['t2m_C']>by['tmax_C']+1e-5)|(by['td2m_C']>by['t2m_C']+1e-4)).sum());relations.append(dict(year=y,relationship='temperature_order',violations=bad,status='FAIL' if bad else 'PASS'))
 save(ranges,str(dest.relative_to(OUT)/'ranges.csv'));save(support,str(dest.relative_to(OUT)/'support.csv'));save(relations,str(dest.relative_to(OUT)/'relations.csv'))
 flags=sum(a['flags']+a['n_inf'] for a in ranges)+sum(a.get('relationship_flags',0) for a in support)+sum(a.get('violations',0)+a.get('mask_disagreement',0) for a in relations)
 result=dict(product=prod,year=y,path=r['path'],sha256=r['sha256'],bands=len(bm),geometry_sites=_fd_config.expected("intersecting_cells"),numeric_sites=len(sites),flags=flags,status='PASS' if flags==0 else 'FAIL');js(result,dest/'complete.json');print('QC_DONE',prod,y,result['status'],flush=True);return result
def land(ds,dest,r):
 rows=[]
 for y in range(2001,2025):
  idx=[i for i,n in enumerate(ds.descriptions,1) if n.startswith(f'lc_{y}_')];assert idx
  v,g=old.read_basin(ds,idx,exclude_blind=False);v[v==ds.nodata]=np.nan;names=[ds.descriptions[i-1] for i in idx];fra=[i for i,n in enumerate(names) if n.endswith('_fraction') and not n.endswith('_valid_fraction')];mode=next(i for i,n in enumerate(names) if n.endswith('_igbp_mode'));z=v[mode];finite=np.isfinite(z);flags=int(((z[finite]!=np.round(z[finite]))|(z[finite]<0)|(z[finite]>17)).sum());f=v[fra];flags+=int(((f<0)|(f>1)).sum());s=np.sum(f,axis=0);ok=np.isfinite(s);flags+=int((abs(s[ok]-1)>1e-5).sum());rows.append(dict(year=y,bands=len(idx),fields=';'.join(names),valid_mode=int(finite.sum()),fraction_sum_min=float(s[ok].min()) if ok.any() else None,fraction_sum_max=float(s[ok].max()) if ok.any() else None,flags=flags,status='PASS' if flags==0 else 'FAIL'))
 save(rows,'V47_LANDCOVER_QC.csv');result=dict(product='LANDCOVER',year=0,status='PASS' if not sum(a['flags'] for a in rows) else 'FAIL',flags=sum(a['flags'] for a in rows));js(result,dest/'complete.json');return result
if __name__=='__main__':
 m=manifest();mainpaths={int(r.year):r.path for r in m[m['product'].eq('LST_MAIN')].itertuples()};out=[]
 for r in m[~m.duplicate_of.fillna('').astype(bool)&m['product'].isin(['LST_WINTER','QC_EXTRA','ERA_DAILY13','LANDCOVER','LST_2025_BUFFER','ERA_2025_BUFFER'])].sort_values(['product','year']).to_dict('records'):
  try:out.append(qc(r,mainpaths))
  except Exception as e:
   traceback.print_exc();out.append(dict(product=r['product'],year=r['year'],status='FAIL',error=str(e)))
  save(out,'V47_YEAR_PRODUCT_COVERAGE.csv')
 print('AUDIT_COMPLETE',flush=True)
