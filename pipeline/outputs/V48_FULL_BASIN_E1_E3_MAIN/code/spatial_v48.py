# -*- coding: utf-8 -*-
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v48 import *
import rasterio
from rasterio.transform import Affine
def run():
 ev=read(OUT/'V48_MAIN_EVENT_EQUAL_EFFECTS.parquet');g=read(V42/'V42_FULL_BASIN_GRID_MANIFEST.csv');analysis=grid();hyd=read(V42/'V42_GRID_EVENT_METRICS.csv',usecols=['site_id','complete24_soil']);allprior=events();g=g.merge(hyd,on='site_id',validate='one_to_one');g['frozen_priority_events']=g.site_id.map(allprior.groupby('site_id').size()).fillna(0).astype(int);data=g.copy();source_rows=[];raster_columns=[]
 keyframes=[read(p) for p in sorted((OUT/'event_chunks').glob('*/SPATIAL_UNIQUE_PAIR_KEYS.parquet'))];keys=pd.concat(keyframes,ignore_index=True);unique={}
 for phase,q in keys.groupby('phase'):
  k=np.unique(q.key.to_numpy(dtype=np.int64));idx=k//1000000;dates=(k%1000000)//2;u=pd.DataFrame(dict(site_id=analysis.site_id.to_numpy()[idx],key=k,date_key=idx*1000000+dates));unique[phase]=u.groupby('site_id').agg(n_unique_satellite_physical_pairs=('key','nunique'),n_unique_calendar_pair_dates=('date_key','nunique'))
 for (end,phase),q in ev.groupby(['endpoint','phase']):
  q=q[q.value.notna()];s=q.groupby('site_id').value.agg(['mean','median','count']);s['positive_fraction']=q.assign(pos=q.value.gt(0)).groupby('site_id').pos.mean();s['negative_fraction']=q.assign(neg=q.value.lt(0)).groupby('site_id').neg.mean();s['zero_fraction']=q.assign(zero=q.value.eq(0)).groupby('site_id').zero.mean();s=s.rename(columns={'mean':'mean_C','median':'median_C','count':'n_events'})
  if end=='E3':s=s.join(unique[phase],how='left')
  pref=end+'_'+phase+'_'
  for field in s:
   name=pref+field;data[name]=data.site_id.map(s[field]);raster_columns.append(name)
  for site,r in s.iterrows():source_rows.append(dict(site_id=site,endpoint=end,phase=phase,**r.to_dict()))
  data[pref+'support_status']=np.where(data[pref+'n_events'].notna(),'ACTUAL_EVENT_SUPPORTED','NO_QUALIFIED_EVENT_SUPPORT')
  data.loc[data.pilot_group.eq('BLIND12'),pref+'support_status']='SEALED12_NOT_ANALYZED';data.loc[~data.complete24_soil,pref+'support_status']='NO_FROZEN_HYDROLOGY_SUPPORT'
 sealed=data.pilot_group.eq('BLIND12');data.loc[sealed,raster_columns]=np.nan
 data['analysis_status']=np.select([sealed,~data.complete24_soil,data.frozen_priority_events.eq(0)],['SEALED12_NOT_ANALYZED','NO_FROZEN_HYDROLOGY_SUPPORT','NO_FROZEN_PRIORITY_EVENT'],default='ANALYZED_SUPPORT_VARIES_BY_ENDPOINT')
 assert len(data)==_fd_config.expected("intersecting_cells") and data.site_id.is_unique and data.loc[sealed,raster_columns].isna().all().all();save(data,'V48_PIXEL_LEVEL_E1_E3.csv');parquet(data,OUT/'V48_SPATIAL_MAPPING_SOURCE.parquet');save(source_rows,'V48_PIXEL_EFFECTS_LONG.csv')
 yearly=[]
 for (year,end,phase),q in ev.groupby(['year','endpoint','phase']):
  q=q[q.value.notna()];z=q.groupby('site_id').value.agg(mean_C='mean',median_C='median',n_events='count').reset_index();z['year']=year;z['endpoint']=end;z['phase']=phase;yearly.append(z)
 annual=pd.concat(yearly,ignore_index=True);parquet(annual,OUT/'V48_PIXEL_YEAR_STAGE_RESPONSES.parquet');save(annual,'V48_PIXEL_YEAR_STAGE_RESPONSES.csv')
 meta=json.loads(register(V47/'runtime_config/V441_ALL_ANNUAL_RASTER_METADATA.json').read_text())[0];transform=Affine(*meta['transform'][:6]);rr,cc=rasterio.transform.rowcol(transform,data.lon,data.lat);rr=np.asarray(rr);cc=np.asarray(cc);assert ((rr>=0)&(rr<meta['height'])&(cc>=0)&(cc<meta['width'])).all();codes={'ANALYZED_SUPPORT_VARIES_BY_ENDPOINT':1,'SEALED12_NOT_ANALYZED':2,'NO_FROZEN_HYDROLOGY_SUPPORT':3,'NO_FROZEN_PRIORITY_EVENT':4};bands=raster_columns+['ANALYSIS_STATUS_CODE'];path=OUT/'V48_ERA01_E1_E3_NATIVE.tif'
 with rasterio.open(path,'w',driver='GTiff',height=meta['height'],width=meta['width'],count=len(bands),dtype='float32',crs='EPSG:4326',transform=transform,nodata=-9999,compress='deflate') as ds:
  for i,col in enumerate(bands,1):
   values=data[col].to_numpy(dtype=float) if col!='ANALYSIS_STATUS_CODE' else data.analysis_status.map(codes).to_numpy(dtype=float);a=np.full((meta['height'],meta['width']),-9999,np.float32);a[rr,cc]=np.where(np.isfinite(values),values,-9999);ds.write(a,i);ds.set_band_description(i,col)
 with rasterio.open(path) as ds:
  for i,col in enumerate(raster_columns,1):
   a=ds.read(i)[rr,cc];expected=data[col].to_numpy(dtype=float);ok=np.isfinite(expected);assert np.allclose(a[ok],expected[ok],atol=1e-5,rtol=0) and (a[~ok]==-9999).all()
 js(dict(status='COMPLETE',geometry_sites=_fd_config.expected("intersecting_cells"),sealed_sites=int(sealed.sum()),interpolated_cells=0,crs='EPSG:4326',transform=list(transform)[:6],bands=bands,status_codes=codes,nodata=-9999,count_definition='Event count is after within-event sensor equality; E3 unique pair counts include pre+post supports of eligible event-satellite contrasts; satellite pairs and distinct calendar dates reported separately',no_support_effect='NA, never0'),OUT/'V48_SPATIAL_SCHEMA.json');ledger('V48_SPATIAL_INPUT_SHA256.csv');print('SPATIAL_COMPLETE',len(data),len(bands),flush=True)
if __name__=='__main__':run()
