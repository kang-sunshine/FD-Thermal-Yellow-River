# -*- coding: utf-8 -*-
from common_v48 import *
from numba import njit,prange,set_num_threads
@njit(parallel=True)
def med(hist,indices,hy):
 nsite=hist.shape[1];nd=len(indices);out=np.full((21,nd,nsite),np.nan,np.float32);counts=np.zeros((21,nd,nsite),np.int16)
 for site in prange(nsite):
  tmp=np.empty(indices.shape[1],np.float32);ys=np.empty(indices.shape[1],np.int16)
  for day in range(nd):
   n=0
   for j in range(indices.shape[1]):
    ix=indices[day,j]
    if ix<0:break
    if np.isfinite(hist[ix,site]):tmp[n]=hist[ix,site];ys[n]=hy[ix];n+=1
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
def run():
 if (OUT/'V48_METHOD_AND_BASELINE_COMPLETE.json').exists():print('REUSE_COMPLETED_CONTROLLED_REPAIR',flush=True);return
 set_num_threads(min(4,os.cpu_count() or 1));g=grid();sid=pd.Index(g.site_id);N=len(g);summ=[];leap=[];dates_affected=[]
 frozen=register(V45/'V45_REQUIREMENTS_COMPLETE.json');rule=json.loads(frozen.read_text())['baseline'];assert 'histFeb29excluded' in rule
 register(V45/'code/requirements_and_climatology_v45.py');register(V47/'code/phase1_v47.py')
 for si in range(4):
  src,per=stream(si);dest=OUT/f'controlled_baseline/stream_{si}';dest.mkdir(parents=True,exist_ok=True)
  if (dest/'complete.json').exists() and (dest/'stream_audit.json').exists():
   cached=json.loads((dest/'stream_audit.json').read_text());summ.append(cached['summary']);leap.extend(cached['leap']);dates_affected.extend(cached['dates']);continue
  ds=pd.DatetimeIndex([d for y in range(2001,2021) for d in pd.date_range(f'{y}-01-30',f'{y}-03-31')]);hist=np.full((len(ds),N),np.nan,np.float32)
  for y in range(2001,2021):
   path=P/f'source_index/{y}/{src}_{per}.parquet';a=read(path,columns=['site_id','source_date','candidate_lst_C'],filters=dtfilter(y,f'{y}-01-30',f'{y}-03-31'));a.source_date=pd.to_datetime(a.source_date);ii=ds.get_indexer(a.source_date);jj=sid.get_indexer(a.site_id);assert (ii>=0).all() and (jj>=0).all();hist[ii,jj]=a.candidate_lst_C
   feb=a[a.source_date.dt.month.eq(2)&a.source_date.dt.day.eq(29)]
   if y%4==0:leap.append(dict(source=src,period=per,source_date=f'{y}-02-29',QA50_historical_observations=len(feb)))
  hy=(ds.year-2001).to_numpy(np.int16);dd=doy(ds);notleap=~((ds.month==2)&(ds.day==29));ixs=[np.flatnonzero((abs(dd-d)<=15)&notleap) for d in range(45,76)];ix=np.full((31,max(map(len,ixs))),-1,np.int32)
  for d,a in enumerate(ixs):ix[d,:len(a)]=a
  changed_count=changed_median=0;maxdiff=0.;nreg=0;fullb=[];fulln=[]
  for lo in range(0,N,256):
   print('BASELINE_REPAIR',si,lo,flush=True)
   cached_path=dest/f'sites_{lo:05d}.npz'
   if cached_path.exists():cached=np.load(cached_path);b,n=cached['median'],cached['count']
   else:b,n=med(hist[:,lo:lo+256],ix,hy)
   oldpath=register(P/f'baseline/stream_{si}/sites_{lo:05d}.npz');old=np.load(oldpath);ob=old['median'][:,44:75];on=old['count'][:,44:75];assert (n<=on).all() and (n<=620).all();assert np.array_equal((n[20][None].astype(int)-n[:20]).sum(axis=0),n[20]);changed_count+=int((n!=on).sum());diff=abs(b-ob);common=np.isfinite(b)&np.isfinite(ob);changed_median+=int((common&(diff>0)).sum());maxdiff=max(maxdiff,float(diff[common].max()) if common.any() else 0.)
   if lo==0:
    for d in [0,15,30]:
     for yr in [0,3,19,20]:
      hix=ixs[d];hix=hix[hy[hix]!=yr] if yr<20 else hix;v=hist[hix,:3];nn=np.isfinite(v).sum(axis=0)
      with warnings.catch_warnings():warnings.simplefilter('ignore');expected=np.nanmedian(v,axis=0)
      expected[nn<30]=np.nan;assert np.array_equal(n[yr,d,:3],nn) and np.allclose(b[yr,d,:3],expected,equal_nan=True);nreg+=3
   np.savez_compressed(dest/f'sites_{lo:05d}.npz',median=b,count=n);fullb.append(b);fulln.append(n)
  base=np.concatenate(fullb,axis=2);counts=np.concatenate(fulln,axis=2)
  summ.append(dict(source=src,period=per,baseline_position_min=45,baseline_position_max=75,changed_count_records=changed_count,changed_finite_medians=changed_median,max_abs_baseline_change_C=maxdiff,direct_regression_cases=nreg))
  for y in range(2001,2026):
   a=read(P/f'source_index/{y}/{src}_{per}.parquet',columns=['site_id','source_date','physical_date','candidate_lst_C'],filters=dtfilter(y,f'{y}-02-14',f'{y}-03-16'));dates=pd.DatetimeIndex(a.source_date);dd=doy(dates)-45;ok=(dd>=0)&(dd<31);a=a[ok].reset_index(drop=True);dd=dd[ok];jj=sid.get_indexer(a.site_id);bi=y-2001 if y<=2020 else 20;b=base[bi,dd,jj];n=counts[bi,dd,jj];a['source']=src;a['period']=per;a['baseline_n']=n;a['clim_median_C']=b;a['anomaly_C']=np.where(n>=30,a.candidate_lst_C.to_numpy()-b,np.nan);a['history_valid']=(n>=30)&np.isfinite(b);a['correction']='EXCLUDE_HISTORICAL_FEB29'
   original=read(P/f'anomalies/stream_{si}/{y}.parquet',columns=['site_id','source_date','baseline_n','anomaly_C'],filters=dtfilter(y,f'{y}-02-14',f'{y}-03-16'));z=a.merge(original,on=['site_id','source_date'],how='left',suffixes=('','_V47'),validate='one_to_one');z['old_history_valid']=z.anomaly_C_V47.notna();z['numeric_change']=abs(z.anomaly_C-z.anomaly_C_V47);assert not (z.history_valid&~z.old_history_valid).any()
   for date,q in z.groupby('source_date'):dates_affected.append(dict(source=src,period=per,source_date=str(date.date()),QA50_targets=len(q),V47_valid_anomalies=int(q.old_history_valid.sum()),corrected_valid_anomalies=int(q.history_valid.sum()),baseline_count_changed=int((q.baseline_n!=q.baseline_n_V47).fillna(False).sum()),numeric_anomalies_changed=int(q.numeric_change.gt(0).sum()),became_missing=int((q.old_history_valid&~q.history_valid).sum()),max_abs_anomaly_change_C=q.numeric_change.max()))
   parquet(z,OUT/f'corrected_anomaly_overrides/stream_{si}/{y}.parquet')
  js(dict(summary=summ[-1],leap=[r for r in leap if r['source']==src and r['period']==per],dates=[r for r in dates_affected if r['source']==src and r['period']==per]),dest/'stream_audit.json');js(dict(status='COMPLETE_CONTROLLED_REPAIR',source=src,period=per,positions=[45,75],originals_modified=False),dest/'complete.json')
 save(summ,'V48_BASELINE_CORRECTION_SUMMARY.csv');save(leap,'V48_FEB29_ACTUAL_HISTORICAL_OBSERVATIONS.csv');save(dates_affected,'V48_AFFECTED_SOURCE_DATES_AND_ANOMALIES.csv');ledger('V48_BASELINE_INPUT_SHA256.csv')
 (OUT/'V48_METHOD_DEFINITION_AUDIT.md').write_text('# V4.8 method definition audit\n\nE1=day mean(POST)-day mean(PRE), within event and satellite, then satellites equal within event and events equal. No night requirement. E3=mean(night-day on actual paired physical days,POST)-mean(night-day on paired physical days,PRE); adjacent days are not E3.\n\nV47 E3-labelled temporal-pair support is only an adjacent-day availability count; it is not a scientific E3 estimate. V48 reconstructs physical-day pairs from actual physical_date, applying no second Aqua shift.\n\nConfirmed defect: V45_REQUIREMENTS_COMPLETE.json explicitly freezes histFeb29excluded and requirements_and_climatology_v45.py excludes February29. V47 instead includes actual February29 observations at no-leap position60. Controlled repair excludes those historical contributors only. Affected baseline positions45..75; all other baseline positions and all raw temperatures are reused unchanged. Real target February29 observations are retained. Original V47 data, code,160-check audit and all hashes remain untouched; internal count identities did not test this calendar-definition mismatch.\n\nActual dates/counts/changed anomalies and all repaired baseline chunks are delivered separately. E1/E3 window boundaries, QA>=0.50, minimum30 historical observations, source-year exclusion and frozen event catalog remain unchanged. Seed20261024,B1000,whole-site bootstrap; primary simultaneous family contains E1 and E3 early endpoints only.\n',encoding='utf-8')
 js(dict(status='COMPLETE',originals_modified=False,affected_positions=[45,75]),OUT/'V48_METHOD_AND_BASELINE_COMPLETE.json');print('BASELINE_REPAIR_COMPLETE',flush=True)
if __name__=='__main__':run()
