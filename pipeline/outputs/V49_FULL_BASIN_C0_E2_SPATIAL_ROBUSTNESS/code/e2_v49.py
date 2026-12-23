# -*- coding: utf-8 -*-
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v49 import *
def avg(x,mask):
 n=mask.sum(axis=1);return np.divide(np.where(mask,x,0).sum(axis=1,dtype=float),n,out=np.full(len(x),np.nan),where=n>0),n
def run():
 if (OUT/'V49_E2_COMPLETE.json').exists():return
 prev=OUT/'V49_E2_INPUT_SHA256.csv'
 if prev.exists():INPUTS.update({r['path']:r for r in pd.read_csv(prev).to_dict('records')})
 g=grid();sid=pd.Index(g.site_id);ev=read(V48/'V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet');m=read(V42/'ACTUAL_MODIS_DEMAND/V42_FIXED_C0_CANDIDATES_AND_RANK1.csv');m=m[m.reference_type.eq('C0')&m['rank'].eq(1)].copy();assert len(m)==_fd_config.expected("rank_one_references") and m.event_id.is_unique and not m.selection_uses_LST.any();a=ev.merge(m[['event_id','site_id','event_anchor','control_anchor','control_year']],on=['event_id','site_id'],validate='one_to_one');assert len(ev)==_fd_config.expected("selected_events") and len(a)==_fd_config.expected("rank_one_references");a['control_anchor']=pd.to_datetime(a.control_anchor);assert (a.anchor==pd.to_datetime(a.event_anchor)).all();assert a.anchor.notna().all() and a.control_anchor.notna().all();a=a.sort_values('event_id').reset_index(drop=True);a['control_id']=a.site_id+'|C0|'+a.control_anchor.dt.strftime('%Y-%m-%d');all_e=read(V42/'V42_FULL_BASIN_EVENTS.csv');starts={s:np.sort(pd.to_datetime(q.rapid_start).unique()) for s,q in all_e.groupby('site_id')};cuts=[]
 for r in a.itertuples():
  v=starts[r.site_id];i=np.searchsorted(v,np.datetime64(r.control_anchor),side='right');cuts.append((pd.Timestamp(v[i])-r.control_anchor).days if i<len(v) else np.inf)
 a['control_next_onset_rel']=cuts;parquet(a,OUT/'V49_FROZEN_C0_EVENT_REGISTRY.parquet');allparts=[];checks=[]
 for src in ['TERRA','AQUA']:
  dest=OUT/f'event_chunks/{src}';dest.mkdir(exist_ok=True,parents=True)
  if (dest/'complete.json').exists():continue
  tensors={}
  for role,anchorcol in [('EVENT','anchor'),('C0','control_anchor')]:
   for per in ['day','night']:
    t=np.full((len(a),len(REL)),np.nan,float)
    for y,part in a.groupby(a[anchorcol].dt.year):
     print('LOAD_CORRECTED',src,role,per,y,len(part),flush=True);lo=max(pd.Timestamp('2001-01-01'),part[anchorcol].min()-pd.Timedelta(days=30));hi=min(pd.Timestamp('2025-02-28'),part[anchorcol].max()+pd.Timedelta(days=10));dates,z=load_corrected(src,per,lo,hi,sid);idx=(part[anchorcol]-lo).dt.days.to_numpy()[:,None]+REL;inside=(idx>=0)&(idx<len(dates));v=z[np.clip(idx,0,len(dates)-1),sid.get_indexer(part.site_id)[:,None]].astype(float);v[~inside]=np.nan;t[part.index]=v;del z
    tensors[(role,per)]=t
  ED,CD,EN,CN=[tensors[k] for k in [('EVENT','day'),('C0','day'),('EVENT','night'),('C0','night')]];common=np.isfinite(ED)&np.isfinite(CD);four=common&np.isfinite(EN)&np.isfinite(CN);rows=[]
  for endpoint,evv,cvv,valid in [('E2',ED,CD,common),('E3_C0_EXPLORATORY',EN-ED,CN-CD,four)]:
   for label,minn,censor in [('MAIN_COMMON_MIN1',1,False),('MIN3',3,False),('BEFORE_NEXT_FROZEN_ONSET',1,True)]:
    mask=valid.copy()
    if censor:mask&=(REL[None,:]<a.next_onset_rel_SM.fillna(np.inf).to_numpy()[:,None])&(REL[None,:]<a.control_next_onset_rel.to_numpy()[:,None])
    pre=mask&((REL>=-30)&(REL<=-6))[None,:];post=mask&((REL>=4)&(REL<=10))[None,:];ep,np_=avg(evv,pre);cp,_=avg(cvv,pre);eo,no=avg(evv,post);co,_=avg(cvv,post);value=(eo-ep)-(co-cp);value[(np_<minn)|(no<minn)]=np.nan;r=a[['event_id','site_id','year','control_id','anchor','control_anchor']].copy();r['source']=src;r['endpoint']=endpoint;r['analysis']=label;r['n_common_pre']=np_;r['n_common_post']=no;r['event_pre_mean']=ep;r['event_post_mean']=eo;r['control_pre_mean']=cp;r['control_post_mean']=co;r['event_change']=eo-ep;r['control_change']=co-cp;r['value']=value;rows.append(r)
    good=np.isfinite(value);direct,nn=avg(evv-cvv,pre);directpost,_=avg(evv-cvv,post);err=float(np.max(abs(value[good]-(directpost-direct)[good]))) if good.any() else 0.;checks.append(dict(source=src,endpoint=endpoint,analysis=label,comparison='COMMON_DATE_DIFFERENCE_IDENTITY',max_error=err,status='PASS' if err<1e-10 else 'FAIL'))
    if label=='MAIN_COMMON_MIN1' and endpoint=='E2':
     refs=[]
     for role,anchorcol in [('EVENT','anchor'),('C0','control_anchor')]:
      ix,jx=np.where((pre|post)&good[:,None]);phys=pd.DatetimeIndex(a[anchorcol].iloc[ix])+pd.to_timedelta(REL[jx],unit='D');si=sid.get_indexer(a.site_id.iloc[ix]);key=si.astype(np.int64)*10000000+phys.to_numpy(dtype='datetime64[D]').astype(np.int64)*4+(2 if src=='AQUA' else 0);refs.append(pd.DataFrame(dict(event_id=a.event_id.to_numpy()[ix],site_id=a.site_id.to_numpy()[ix],role=role,source=src,physical_date=phys.to_numpy(),relative_day=REL[jx],observation_key=key,event_anomaly_C=ED[ix,jx],control_anomaly_C=CD[ix,jx])))
     parquet(pd.concat(refs,ignore_index=True),dest/'ACTUAL_COMMON_DATE_REFERENCES.parquet')
  parquet(pd.concat(rows,ignore_index=True),dest/'SATELLITE_EFFECTS.parquet');js(dict(status='COMPLETE',source=src,pairs=len(a)),dest/'complete.json');ledger('V49_E2_INPUT_SHA256.csv')
 d=pd.concat([read(p) for p in sorted((OUT/'event_chunks').glob('*/SATELLITE_EFFECTS.parquet'))],ignore_index=True);equal=combine(d);parquet(d,OUT/'V49_SATELLITE_EVENT_EFFECTS.parquet');parquet(equal,OUT/'V49_EVENT_EQUAL_EFFECTS.parquet')
 skeleton=a[['event_id','site_id','year']].assign(_k=1).merge(d[['endpoint','analysis']].drop_duplicates().assign(_k=1),on='_k').drop(columns='_k');complete=skeleton.merge(equal,on=['event_id','site_id','year','endpoint','analysis'],how='left',validate='one_to_one');complete['source']='ALL_SENSORS_EVENT_EQUAL';complete['n_sensors']=complete.n_sensors.fillna(0).astype(int);parquet(pd.concat([d,complete],ignore_index=True),OUT/'V49_E2_EVENT_LEVEL.parquet');support=[]
 for key,q in d.groupby(['endpoint','analysis','source']):support.append(dict(endpoint=key[0],analysis=key[1],source=key[2],frozen_pairs=len(a),eligible_pairs=int(q.value.notna().sum()),no_common_pre=int(q.n_common_pre.eq(0).sum()),no_common_post=int(q.n_common_post.eq(0).sum()),common_pre_event_references=int(q.n_common_pre.sum()),common_post_event_references=int(q.n_common_post.sum())))
 save(support,'V49_C0_SUPPORT_AUDIT.csv');save(checks,'V49_COMMON_DATE_NUMERIC_VALIDATION.csv');assert all(r['status']=='PASS' for r in checks);ledger('V49_E2_INPUT_SHA256.csv');js(dict(status='COMPLETE',frozen_events=_fd_config.expected("selected_events"),frozen_C0_rank1=_fd_config.expected("rank_one_references"),new_matching=False,primary='Same-source common actual relative dates',corrected_interface='V47 sparse base plus mandatory V48 exclusion-of-historical-Feb29 overrides; no uncorrected fallback'),OUT/'V49_E2_COMPLETE.json');print('E2_COMPLETE',flush=True)
if __name__=='__main__':run()
