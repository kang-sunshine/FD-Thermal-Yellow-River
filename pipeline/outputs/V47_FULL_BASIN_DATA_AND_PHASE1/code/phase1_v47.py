from audit_v47 import *
import warnings
from numba import njit,prange,set_num_threads
P=OUT/'phase1';P.mkdir(exist_ok=True)
def noleap(d):return np.asarray(d.dayofyear-(d.is_leap_year&(d.month>2)).astype(int),dtype=np.int16)
def extract():
 m=pd.read_csv(OUT/'V47_ALL_DATASET_MANIFEST.csv');m=m[m['product'].isin(['LST_MAIN','LST_WINTER','LST_2025_BUFFER'])];g0=old.grid();hyd=pd.read_csv(V42/'V42_GRID_EVENT_METRICS.csv');valid=set(hyd.loc[hyd.complete24_soil,'site_id']);records=[]
 for y in range(2001,2026):
  dst=P/f'source_index/{y}';dst.mkdir(parents=True,exist_ok=True)
  if (dst/'complete.json').exists():continue
  dates=pd.date_range(f'{y}-01-01',f'{y}-02-28' if y==2025 else f'{y}-12-31');arrays=None;present=np.zeros((4,len(dates)),bool);bands=[]
  for prod in ['LST_MAIN','LST_WINTER','LST_2025_BUFFER']:
   q=m[m['product'].eq(prod)&m.year.eq(y)]
   if q.empty:continue
   # Earlier accepted historical input is canonical when a proven equivalent alternate exists.
   rr=q.iloc[0];print('PHASE1_INDEX',y,prod,flush=True)
   with rasterio.Env(GDAL_CACHEMAX=1536<<20),rasterio.open(rr.path) as ds:
    bm=parse(ds,L,prod,y);vv,sg=old.read_basin(ds,list(range(1,ds.count+1)));vv[vv==ds.nodata]=np.nan
    keep=sg.site_id.isin(valid).to_numpy();sg=sg[keep];vv=vv[:,keep]
    if arrays is None:
     arrays={f:np.full((4,len(dates),len(sg)),np.nan,np.float32) for f in L};sg[['site_id','lon','lat','pilot_group']].to_csv(P/'analysis_grid.csv',index=False)
    for (src,per),z in bm.groupby(['source','period']):
     stream=(src=='AQUA')*2+(per=='night');dsdates=sorted(z.source_date.unique());di=np.asarray((pd.to_datetime(dsdates)-dates[0]).days);assert not present[stream,di].any();present[stream,di]=True
     for f in L:arrays[f][stream,di,:]=vv[z[z.field.eq(f)].sort_values('source_date').band.to_numpy()-1]
    bands.extend(bm.assign(product=prod,path=rr.path,sha256=rr.sha256).to_dict('records'))
  assert arrays is not None
  save(bands,str((dst/'source_bands.csv').relative_to(OUT)));count=0
  year_support=[]
  for si in range(4):
   src=['TERRA','AQUA'][si//2];per=['day','night'][si%2];C,N,F,R,T=[arrays[f][si] for f in L];qa=np.isfinite(C)&np.isfinite(F)&(F>=.5)&np.isfinite(T)&(T>=0)&(T<=24)
   # Compact arrays retain real missingness; Parquet stores unique actually valid QA observations.
   np.savez_compressed(dst/f'{src}_{per}.npz',candidate=C,eligible=qa,present=present[si],dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'),native=N,fraction=F,recovered=R,hour=T)
   di,site=np.where(qa);physical=dates[di]+pd.to_timedelta(int(si==3),unit='D');table=pd.DataFrame(dict(site_id=sg.site_id.to_numpy()[site],source=src,source_date=dates[di].to_numpy(),physical_date=physical.to_numpy(),period=per,variable='candidate_lst_C',candidate_lst_C=C[di,site],native_strict_lst_C=N[di,site],candidate_strict_fraction=F[di,site],recovered_QA0_fraction=R[di,site],candidate_local_solar_hour=T[di,site]))
   table=table.astype({k:'string' for k in ['site_id','source','period','variable']});table.to_parquet(dst/f'{src}_{per}.parquet',index=False);count+=len(table)
   year_support.append(dict(year=y,source=src,period=per,analysis_sites=len(sg),actual_source_dates=int(present[si].sum()),QA50_observations=int(qa.sum()),sites_with_QA50=int(qa.any(axis=0).sum()),dates_with_QA50=int(qa.any(axis=1).sum()),QA50_fraction_of_calendar=float(qa.mean()),QA50_fraction_of_available_source=float(qa.sum()/(present[si].sum()*len(sg))) if present[si].any() else None))
  save(year_support,str((dst/'support.csv').relative_to(OUT)))
  js(dict(year=y,n_sites=len(sg),QA50_observations=count,status='COMPLETE'),dst/'complete.json')
def load_stream(si,years):
 src=['TERRA','AQUA'][si//2];per=['day','night'][si%2];values=[];dates=[]
 for y in years:
  z=np.load(P/f'source_index/{y}/{src}_{per}.npz');v=z['candidate'];v[~z['eligible']]=np.nan;values.append(v);dates.extend(z['dates'])
 return np.concatenate(values),pd.DatetimeIndex(dates)
@njit(parallel=True)
def medians(hist,indices,hy):
 nsite=hist.shape[1];out=np.full((21,365,nsite),np.nan,np.float32);counts=np.zeros((21,365,nsite),np.int16)
 for site in prange(nsite):
  tmp=np.empty(indices.shape[1],np.float32);ys=np.empty(indices.shape[1],np.int16)
  for day in range(365):
   n=0
   for j in range(indices.shape[1]):
    ix=indices[day,j]
    if ix<0:break
    val=hist[ix,site]
    if np.isfinite(val):tmp[n]=val;ys[n]=hy[ix];n+=1
   if n==0:continue
   order=np.argsort(tmp[:n]);v=tmp[:n][order];labels=ys[:n][order];nc=np.zeros(20,np.int16);before=np.zeros(20,np.int16);mid=n//2
   for j in range(n):
    nc[labels[j]]+=1
    if j<mid:before[labels[j]]+=1
   for target in range(21):
    total=n-(nc[target] if target<20 else 0);counts[target,day,site]=total
    if total<30:continue
    if target==20:out[target,day,site]=(v[(n-1)//2]+v[n//2])/2;continue
    k=(total-1)//2;idx=mid;rank=mid-before[target]
    while rank>k:
     idx-=1
     if labels[idx]!=target:rank-=1
    while rank<k or labels[idx]==target:
     if labels[idx]!=target:rank+=1
     idx+=1
    ans=v[idx]
    if total%2==0:
     idx+=1
     while labels[idx]==target:idx+=1
     ans=(ans+v[idx])/2
    out[target,day,site]=ans
 return out,counts
def baseline():
 set_num_threads(min(4,os.cpu_count() or 1));rows=[]
 for si in range(4):
  dest=P/f'baseline/stream_{si}';dest.mkdir(parents=True,exist_ok=True)
  if (dest/'complete.json').exists():continue
  hist,dates=load_stream(si,range(2001,2021));doy=noleap(dates);hy=(dates.year-2001).to_numpy(dtype=np.int16);ixs=[]
  for d in range(1,366):
   dist=abs(doy-d);ixs.append(np.flatnonzero(np.minimum(dist,365-dist)<=15))
  indices=np.full((365,max(map(len,ixs))),-1,np.int32)
  for i,a in enumerate(ixs):indices[i,:len(a)]=a
  # Regression against direct frozen-definition numpy medians before full execution.
  test=hist[:,:min(3,hist.shape[1])].copy();calc,ct=medians(test,indices,hy)
  for d in [0,58,59,60,364]:
   for yr in [0,2,19,20]:
    ix=ixs[d];ix=ix[hy[ix]!=yr] if yr<20 else ix;z=test[ix];n=np.isfinite(z).sum(axis=0)
    with warnings.catch_warnings():warnings.simplefilter('ignore');expected=np.nanmedian(z,axis=0)
    expected[n<30]=np.nan;assert np.array_equal(ct[yr,d],n) and np.allclose(calc[yr,d],expected,equal_nan=True)
  # Site chunks permit deterministic restart and bound temporary memory.
  for lo in range(0,hist.shape[1],256):
   cp=dest/f'sites_{lo:05d}.npz'
   if cp.exists():continue
   print('PHASE1_BASELINE',si,lo,flush=True);b,n=medians(hist[:,lo:lo+256],indices,hy);temporary=cp.with_name(cp.stem+'.partial.npz');np.savez_compressed(temporary,median=b,count=n);temporary.replace(cp)
  js(dict(stream=si,n_sites=hist.shape[1],reference_years=[2001,2020],excluded_target_years=list(range(2001,2021)),forward_years_use_all_history=True,minimum_actual_observations=30,half_window_noleap_days=15,statistic='median',direct_definition_regression='PASS'),dest/'complete.json')
def anomalies_and_support():
 grids=pd.read_csv(P/'analysis_grid.csv');e=pd.read_csv(V42/'V42_FULL_BASIN_EVENTS.csv');e=e[e.priority_for_thermal&~e.pilot_group.eq('BLIND12')];c=pd.read_csv(V42/'ACTUAL_MODIS_DEMAND/V42_FIXED_C0_CANDIDATES_AND_RANK1.csv');c=c[c.reference_type.eq('C0')&c['rank'].eq(1)];events=e[['event_id','site_id','tSM_sustained_ge40']].rename(columns={'tSM_sustained_ge40':'anchor'}).assign(role='EVENT');controls=c[['event_id','site_id','control_anchor']].rename(columns={'control_anchor':'anchor'}).assign(role='C0');windows=pd.concat([events,controls],ignore_index=True);windows['site_index']=grids.set_index('site_id').index.get_indexer(windows.site_id);assert windows.site_index.ge(0).all();windows['anchor']=pd.to_datetime(windows.anchor);allstats=[]
 phases={'PRE30_6':(-30,-6),'POST4_10':(4,10),'POST11_30':(11,30),'POST31_60':(31,60)}
 for si in range(4):
  target=P/f'anomalies/stream_{si}';target.mkdir(parents=True,exist_ok=True)
  src=['TERRA','AQUA'][si//2];per=['day','night'][si%2];valids=[];all_dates=[]
  bdir=P/f'baseline/stream_{si}';chunks=[np.load(p) for p in sorted(bdir.glob('sites_*.npz')) if '.partial.' not in p.name];base=np.concatenate([z['median'] for z in chunks],axis=2);counts=np.concatenate([z['count'] for z in chunks],axis=2)
  for y in range(2001,2026):
   raw=np.load(P/f'source_index/{y}/{src}_{per}.npz');dates=pd.DatetimeIndex(raw['dates']);di=noleap(dates)-1;bi=y-2001 if y<=2020 else 20;C=raw['candidate'];n=counts[bi,di];B=base[bi,di];ok=raw['eligible']&(n>=30)&np.isfinite(B);valids.append(ok);all_dates.extend(dates+pd.to_timedelta(int(si==3),unit='D'))
   dest=target/f'{y}.parquet'
   if not dest.exists():
    dd,ss=np.where(ok);temporary=dest.with_name(dest.name+'.partial.parquet');table=pd.DataFrame(dict(site_id=grids.site_id.to_numpy()[ss],source=src,period=per,source_date=dates[dd].to_numpy(),physical_date=(dates[dd]+pd.to_timedelta(int(si==3),unit='D')).to_numpy(),candidate_lst_C=C[dd,ss],clim_median_C=B[dd,ss],baseline_n=n[dd,ss],baseline_excluded_year=y if y<=2020 else 0,anomaly_C=C[dd,ss]-B[dd,ss]));table=table.astype(dict(site_id='string',source='string',period='string',baseline_excluded_year='int16'));table.to_parquet(temporary,index=False);temporary.replace(dest)
  valid=np.concatenate(valids);dates=pd.DatetimeIndex(all_dates);np.save(target/'valid_bitmap.npy',np.packbits(valid,axis=1));daily0=dates[0];assert (np.diff(dates.values)==np.timedelta64(1,'D')).all();stat=[]
  for phase,(lo,hi) in phases.items():
   anchor=(windows.anchor-daily0).dt.days.to_numpy();idx=anchor[:,None]+np.arange(lo,hi+1);inside=(idx>=0)&(idx<len(dates));safe=np.clip(idx,0,len(dates)-1);support=valid[safe,windows.site_index.to_numpy()[:,None]]&inside;n=support.sum(axis=1);adjacent=(support[:,:-1]&support[:,1:]).sum(axis=1);stat.append(windows[['event_id','site_id','role','anchor']].assign(source=src,period=per,phase=phase,valid_days=n,adjacent_valid_pairs=adjacent,design_days=hi-lo+1));
   linkpath=target/f'event_observation_links_{phase}.parquet'
   if not linkpath.exists():
    ei,daypos=np.where(support);pi=safe[ei,daypos];links=windows.iloc[ei][['event_id','site_id','role','anchor']].reset_index(drop=True).assign(source=src,period=per,phase=phase,physical_date=dates[pi].to_numpy(),source_date=(dates[pi]-pd.to_timedelta(int(si==3),unit='D')).to_numpy(),relative_day=daypos+lo,variable='anomaly_C');links=links.astype({f:'string' for f in ['event_id','site_id','role','source','period','phase','variable']});tmp=linkpath.with_name(linkpath.name+'.partial.parquet');links.to_parquet(tmp,index=False);tmp.replace(linkpath)
  out=pd.concat(stat,ignore_index=True);out.to_parquet(target/'event_support.parquet',index=False);allstats.append(out);print('PHASE1_ANOMALY_SUPPORT',si,flush=True)
 support=pd.concat(allstats,ignore_index=True);support.to_parquet(P/'V47_EVENT_STAGE_SUPPORT.parquet',index=False);s=[]
 for keys,q in support.groupby(['role','source','period','phase']):
  usable=q[q.valid_days.gt(0)];s.append(dict(zip(['role','source','period','phase'],keys),design_events=q.event_id.nunique(),events_with_actual_anomaly=usable.event_id.nunique(),sites_with_actual_anomaly=usable.site_id.nunique(),event_reused_valid_days=int(q.valid_days.sum())))
 save(s,'V47_PHASE1_EVENT_SUPPORT_SUMMARY.csv')
 matched=[]
 for keys,q in support.groupby(['source','period','phase']):
  z=q.pivot(index=['event_id','site_id'],columns='role',values='valid_days').fillna(0);ok=z['EVENT'].gt(0)&z['C0'].gt(0);matched.append(dict(source=keys[0],period=keys[1],phase=keys[2],E2_events_with_both_event_and_C0_support=int(ok.sum()),E2_sites=z[ok].index.get_level_values('site_id').nunique(),event_days_in_supported_matches=int(z.loc[ok,'EVENT'].sum()),C0_days_in_supported_matches=int(z.loc[ok,'C0'].sum())))
 save(matched,'V47_PHASE1_E2_MATCHED_SUPPORT.csv')
 temporal=[];prepost=[]
 for keys,q in support.groupby(['role','source','period','phase']):
  use=q[q.adjacent_valid_pairs.gt(0)];temporal.append(dict(role=keys[0],source=keys[1],period=keys[2],phase=keys[3],events_with_adjacent_calendar_pair=use.event_id.nunique(),sites=use.site_id.nunique(),event_reused_adjacent_pairs=int(q.adjacent_valid_pairs.sum())))
 for keys,q in support.groupby(['role','source','period']):
  z=q.pivot(index=['event_id','site_id'],columns='phase',values='valid_days')
  for post in ['POST4_10','POST11_30','POST31_60']:
   ok=z.PRE30_6.gt(0)&z[post].gt(0);prepost.append(dict(role=keys[0],source=keys[1],period=keys[2],post=post,events_with_PRE_and_POST=int(ok.sum()),sites=z[ok].index.get_level_values('site_id').nunique()))
 save(temporal,'V47_PHASE1_E3_TEMPORAL_PAIR_SUPPORT.csv');save(prepost,'V47_PHASE1_PRE_POST_SUPPORT.csv')
 # Same physical-day pairing, keeping source offsets distinct. Unique observations remain in anomaly partitions.
 pairs=[]
 for source in ['TERRA','AQUA']:
  offset=0 if source=='TERRA' else 1;day=np.unpackbits(np.load(P/f'anomalies/stream_{0 if source=="TERRA" else 2}/valid_bitmap.npy'),axis=1)[:,:len(grids)].astype(bool);night=np.unpackbits(np.load(P/f'anomalies/stream_{1 if source=="TERRA" else 3}/valid_bitmap.npy'),axis=1)[:,:len(grids)].astype(bool)
  aligned=np.zeros_like(day);aligned[offset:]=night[:len(night)-offset] if offset else night;paired=day&aligned;origin=pd.Timestamp('2001-01-01')
  for phase,(lo,hi) in phases.items():
   ix=(windows.anchor-origin).dt.days.to_numpy()[:,None]+np.arange(lo,hi+1);inside=(ix>=0)&(ix<len(day));v=paired[np.clip(ix,0,len(day)-1),windows.site_index.to_numpy()[:,None]]&inside;n=v.sum(axis=1)
   for role in ['EVENT','C0']:
    use=windows.role.eq(role).to_numpy();ok=use&(n>0);pairs.append(dict(source=source,role=role,phase=phase,events_with_same_physical_day_pair=int(ok.sum()),paired_event_days=int(n[use].sum()),sites=windows.loc[ok,'site_id'].nunique()))
 save(pairs,'V47_PHASE1_PHYSICAL_DAY_PAIR_SUPPORT.csv')
def finish():
 save(pd.concat([pd.read_csv(p) for p in (P/'source_index').glob('*/support.csv')]),'V47_PHASE1_YEAR_SOURCE_QA_SUPPORT.csv')
 files=[]
 for p in P.rglob('*'):
  if p.is_file():files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
 save(files,'V47_PHASE1_DATA_SHA256.csv');js(dict(site_key='site_id',observation_key=['site_id','source','source_date','period','variable'],physical_date='source_date+1 for Aqua night; unchanged otherwise',baseline='Median of QA50 actual observations, same site/source/period;2001-2020;cyclic no-leap ±15;target reference year excluded;minimum30',leap_day='Feb29=60,Mar1=60; raw dates remain unique',BLIND12='Excluded temperature labels; geometry retained in authorized grid manifest',shared_observations='Stored once in source/anomaly partitions; event reuse counts are not independent observations',stages={'PRE30_6':[-30,-6],'POST4_10':[4,10],'POST11_30':[11,30],'POST31_60':[31,60]}),P/'FIELD_DICTIONARY.json')
 import pyarrow.parquet as pq
 schema={};parquet_counts=[]
 for p in P.rglob('*.parquet'):
  meta=pq.ParquetFile(p);key=str(p.relative_to(P));schema[key]=str(meta.schema_arrow);parquet_counts.append(dict(path=str(p),rows=meta.metadata.num_rows,row_groups=meta.metadata.num_row_groups))
 js(schema,P/'PARQUET_SCHEMA.json');save(parquet_counts,'V47_PHASE1_PARQUET_ROW_COUNTS.csv')
 for p in [P/'FIELD_DICTIONARY.json',P/'PARQUET_SCHEMA.json']:files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
 save(files,'V47_PHASE1_DATA_SHA256.csv')
 counts=[json.loads(p.read_text()) for p in (P/'source_index').glob('*/complete.json')];report=['# V47 Phase1 execution','',f'Completed source indexing for {len(counts)} year partitions including2025buffer; actual QA50 observation rows={sum(r["QA50_observations"] for r in counts)}.','Full-basin geometry and analysis-site eligibility are recorded in the corresponding manifests. BLIND12 labels remain sealed.','Historical median baseline and leave-year-out anomalies computed.2021–2024 use fixed2001–2020history. No models or effect sizes estimated.','See V47_PHASE1_EVENT_SUPPORT_SUMMARY.csv and V47_PHASE1_PHYSICAL_DAY_PAIR_SUPPORT.csv; event-reused days do not represent independent remotely sensed records.','All data partitions, task checkpoints, field dictionary and SHA inventory accompany this report.']
 (OUT/'V47_PHASE1_EXECUTION_REPORT.md').write_text('\n\n'.join(report),encoding='utf-8');js(dict(status='COMPLETE',years=25,source_rows=sum(r['QA50_observations'] for r in counts)),P/'COMPLETE.json')
if __name__=='__main__':
 gates=json.loads((OUT/'V47_FINAL_ACCEPTANCE_GATE.json').read_text());assert gates['phase1_authorized'],'Core data gate blocks Phase1'
 extract();baseline();anomalies_and_support();finish()
