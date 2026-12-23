# -*- coding: utf-8 -*-
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v49 import *
from pyproj import CRS,Transformer
from scipy.spatial import cKDTree
from numba import njit
@njit
def components(n,pairs,start,end):
 parent=np.arange(n);edges=0
 for k in range(len(pairs)):
  i,j=pairs[k]
  if start[i]>end[j] or start[j]>end[i]:continue
  a=i;b=j
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  while parent[b]!=b:parent[b]=parent[parent[b]];b=parent[b]
  if a!=b:parent[b]=a
  edges+=1
 for i in range(n):
  a=i
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  parent[i]=a
 return parent,edges
def weather(e):
 out=[];diags=[]
 for year,q in e.groupby('year'):
  q=q.sort_values('event_id').reset_index(drop=True);lat=np.deg2rad(q.lat.to_numpy());lon=np.deg2rad(q.lon.to_numpy());xyz=np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]);pairs=cKDTree(xyz).query_pairs(2*np.sin(200/(2*6371)),output_type='ndarray');start=pd.to_datetime(q.rapid_start).to_numpy(dtype='datetime64[D]').astype(np.int64);end=pd.to_datetime(q.t0_sustained_ge20).to_numpy(dtype='datetime64[D]').astype(np.int64);assert (end>=start).all();roots,nedge=components(len(q),pairs,start,end);u=sorted(set(roots));mp={r:f'WX200_Y{year}_{k:05d}' for k,r in enumerate(u)};q['weather_cluster_200']=[mp[r] for r in roots];out.append(q);diags.append(dict(year=int(year),analysis_events=len(q),spatial_candidate_pairs=len(pairs),actual_overlap_edges=int(nedge),weather_components=len(u)));print('WEATHER_YEAR',year,len(q),len(u),nedge,flush=True)
 return pd.concat(out,ignore_index=True),diags
def run():
 if (OUT/'V49_DESIGN_COMPLETE.json').exists():return
 crs=CRS.from_proj4('+proj=laea +lat_0=36 +lon_0=107 +datum=WGS84 +units=m +no_defs');plan=dict(frozen_before_new_E2_results=True,timestamp=datetime.datetime.now().astimezone().isoformat(),B=B,seed=SEED,projection=crs.to_wkt(),projection_origin_lon_lat=[107,36],block_origin_m=[0,0],main_size_m=200000,supplementary_sizes_m=[100000,300000],assignment='floor(easting/size),floor(northing/size); all geometric grid centers; no offset or size tuned to effects',weather='Same-year overlapping inclusive [rapid_start,t0_sustained_ge20],great-circle6371km distance<=200km,connected components; same as frozenV38',weather_universe='All nonblind priority events, matching the original weather-cluster universe; full catalogue retained',large_component_diagnostics=dict(global_fraction_gt=.10,within_year_fraction_gt=.50,joint_long_transitive_chain=dict(events_gt=1000,span_days_gt=90,bbox_diagonal_km_gt=800)),shared_observation_rule='A physical observation used by different weather components is unresolved dependence; do not merge weather components using LST or fabricate clusters; withhold confirmatory weather CI if unresolved',primary_simultaneous_family=['E1','E3'],E2_interval='Independent nominal95; no newthree-endpoint simultaneous family')
 js(plan,OUT/'V49_SPATIAL_DESIGN_LOCK.json');g=read(V42/'V42_FULL_BASIN_GRID_MANIFEST.csv');ev=read(V48/'V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet');assert len(ev)==_fd_config.expected("selected_events");tr=Transformer.from_crs('EPSG:4326',crs,always_xy=True);g['laea_easting_m'],g['laea_northing_m']=tr.transform(g.lon.to_numpy(),g.lat.to_numpy());analysis=set(grid().site_id);g['analysis_grid']=g.site_id.isin(analysis);blocks=[]
 for size in [100,200,300]:
  bx=np.floor(g.laea_easting_m/(size*1000)).astype(int);by=np.floor(g.laea_northing_m/(size*1000)).astype(int);col=f'block_{size}km';g[col]=[f'LAEA{size}_X{x:+d}_Y{y:+d}' for x,y in zip(bx,by)];counts=ev.site_id.map(g.set_index('site_id')[col]).value_counts()
  for block,q in g.groupby(col):blocks.append(dict(size_km=size,block_id=block,geometry_grids=len(q),analysis_grids=int(q.analysis_grid.sum()),frozen_priority_events=int(counts.get(block,0))))
 save(g,'V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv');save(blocks,'V49_FIXED_BLOCK_COUNTS.csv');parquet(g,OUT/'V49_FIXED_BLOCK_MEMBERSHIP.parquet')
 reg(ROOT/'outputs/V38_EVENT_REFERENCE_AND_SPATIAL_ANALYSIS_ONLY/code/expansion_signals_v38.py');old=read(ROOT/'outputs/V38_EVENT_REFERENCE_AND_SPATIAL_ANALYSIS_ONLY/EXPANSION_INGEST_AND_SIGNALS/V38_EXPANDED_FROZEN_EVENT_REGISTRY.csv',usecols=['event_id','site_id','year','rapid_start','t0_sustained_ge20','lon','lat','expanded_weather_cluster_200']);replay,_=weather(old);z=replay[['event_id','weather_cluster_200']].merge(old[['event_id','expanded_weather_cluster_200']],on='event_id',validate='one_to_one');ok=bool(z.groupby('weather_cluster_200').expanded_weather_cluster_200.nunique().eq(1).all() and z.groupby('expanded_weather_cluster_200').weather_cluster_200.nunique().eq(1).all());assert ok,'Frozen weather relation failed replay';save(z,'V49_FROZEN_WEATHER_DEFINITION_REPLAY.csv')
 full,diags=weather(ev);parquet(full,OUT/'V49_WEATHER_EVENT_MEMBERSHIP.parquet');comps=[]
 for key,q in full.groupby('weather_cluster_200'):
  start=pd.to_datetime(q.rapid_start).min();end=pd.to_datetime(q.t0_sustained_ge20).max();dy=np.deg2rad(q.lat.max()-q.lat.min());dx=np.deg2rad(q.lon.max()-q.lon.min());lat1=np.deg2rad(q.lat.min());lat2=np.deg2rad(q.lat.max());diag=6371*2*np.arcsin(np.sqrt(np.clip(np.sin(dy/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dx/2)**2,0,1)));fraction=len(q)/int(full.year.eq(q.year.iloc[0]).sum());glob=len(q)/len(full);span=(end-start).days;large=glob>.1 or fraction>.5 or (len(q)>1000 and span>90 and diag>800);comps.append(dict(cluster_id=key,year=int(q.year.iloc[0]),n_events=len(q),n_sites=q.site_id.nunique(),year_event_fraction=fraction,all_event_fraction=glob,development_span_days=span,bbox_diagonal_km=diag,large_transitive_component=large))
 save(comps,'V49_WEATHER_COMPONENT_DIAGNOSTICS.csv');save(diags,'V49_WEATHER_YEAR_CONSTRUCTION.csv');all_e=read(V42/'V42_FULL_BASIN_EVENTS.csv');assign=all_e[['event_id','site_id','year','priority_for_thermal','pilot_group']].merge(full[['event_id','weather_cluster_200']],on='event_id',how='left',validate='one_to_one');assign['cluster_scope_status']=np.select([assign.weather_cluster_200.notna(),assign.pilot_group.eq('BLIND12')],['ANALYSIS_PRIORITY_EVENT_ASSIGNED','SEALED_OUTSIDE_ANALYSIS_UNIVERSE'],default='NONPRIORITY_OUTSIDE_FROZEN_ANALYSIS_UNIVERSE');parquet(assign,OUT/'V49_ALL_FROZEN_EVENT_CLUSTER_SCOPE.parquet');ledger('V49_DESIGN_INPUT_SHA256.csv');js(dict(status='COMPLETE',geometry_grids=len(g),priority_events=len(full),assigned_priority_events=int(full.weather_cluster_200.notna().sum()),weather_components=full.weather_cluster_200.nunique(),frozen_subset_partition_replay=ok,large_components=sum(r['large_transitive_component'] for r in comps),effect_values_read_for_clustering=False),OUT/'V49_DESIGN_COMPLETE.json')
if __name__=='__main__':run()
