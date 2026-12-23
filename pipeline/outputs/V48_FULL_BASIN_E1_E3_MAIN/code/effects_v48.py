# -*- coding: utf-8 -*-
from common_v48 import *
def load_period(src,per,lo,hi,sid):
 offset=int(src=='AQUA' and per=='night');dates=pd.date_range(lo,hi);shape=(len(dates),len(sid));a=np.full(shape,np.nan,np.float32);rec=np.full(shape,np.nan,np.float32);native=np.zeros(shape,bool);fixed=np.zeros(shape,bool);source_lo=lo-pd.Timedelta(days=offset);source_hi=hi-pd.Timedelta(days=offset);si=(src=='AQUA')*2+(per=='night')
 for y in range(max(2001,source_lo.year),min(2025,source_hi.year)+1):
  path=P/f'anomalies/stream_{si}/{y}.parquet'
  z=read(path,columns=['site_id','source_date','physical_date','anomaly_C'],filters=dtfilter(y,source_lo,source_hi));assert ((z.physical_date-z.source_date)==pd.Timedelta(days=offset)).all();ii=dates.get_indexer(z.physical_date);jj=sid.get_indexer(z.site_id);assert (ii>=0).all() and (jj>=0).all();a[ii,jj]=z.anomaly_C
  patch=OUT/f'corrected_anomaly_overrides/stream_{si}/{y}.parquet'
  q=read(patch,columns=['site_id','source_date','physical_date','anomaly_C','baseline_n','baseline_n_V47'],filters=dtfilter(y,source_lo,source_hi));ii=dates.get_indexer(q.physical_date);jj=sid.get_indexer(q.site_id);assert (ii>=0).all() and (jj>=0).all();a[ii,jj]=q.anomaly_C;fixed[ii,jj]=q.baseline_n.ne(q.baseline_n_V47).to_numpy()
  if per=='night':
   z=read(P/f'source_index/{y}/{src}_{per}.parquet',columns=['site_id','physical_date','source_date','candidate_strict_fraction','recovered_QA0_fraction','native_strict_lst_C'],filters=dtfilter(y,source_lo,source_hi));ii=dates.get_indexer(z.physical_date);jj=sid.get_indexer(z.site_id);rec[ii,jj]=z.recovered_QA0_fraction/z.candidate_strict_fraction;native[ii,jj]=z.native_strict_lst_C.notna()
 return dates,a,rec,native,fixed
def means(x,mask):
 valid=mask&np.isfinite(x);n=valid.sum(axis=1);s=np.where(valid,x,0).sum(axis=1,dtype=float);return np.divide(s,n,out=np.full(len(n),np.nan),where=n>0),n
def stages(day,night,recovery,native,rel,cut,cycle=False,censor=False):
 result=[];off=int(cycle);NR=rel+off
 for phase,(lo,hi) in PHASES.items():
  mask=np.broadcast_to((rel>=lo)&(rel<=hi)&(NR>=lo)&(NR<=hi),day.shape).copy()
  if censor:mask&=(rel[None,:]<cut[:,None])&(NR[None,:]<cut[:,None])
  dm,dn=means(day,mask);paired=mask&np.isfinite(day)&np.isfinite(night);pm,pn=means(night-day,paired);dpm,_=means(day,paired);npm,_=means(night,paired)
  r=dict(phase=phase,day_mean=dm,day_n=dn,pair_D_mean=pm,pair_n=pn,paired_day_mean=dpm,paired_night_mean=npm)
  for label,thr in [('0',0.),('05',.5)]:
   r['day_warm'+label],_=means((day>thr).astype(float),mask&np.isfinite(day));r['pair_warm'+label],_=means((night>thr).astype(float)-(day>thr).astype(float),paired)
  r['pair_recovery_share'],_=means(recovery,paired);r['pair_recovered_n']=(paired&np.isfinite(recovery)&(recovery>0)).sum(axis=1);r['pair_native_temperature_n']=(paired&native).sum(axis=1)
  result.append(r)
 return result
def source_effects(ev,src,stage,variant):
 pre=stage[0];rows=[]
 for post in stage[1:]:
  base=ev[['event_id','site_id','year','pilot_group','next_frozen_onset','next_onset_rel_SM']].reset_index(drop=True).copy();base['source']=src;base['phase']=post['phase'];base['variant']=variant
  for endpoint,key,nkey in [('E1','day_mean','day_n'),('E3','pair_D_mean','pair_n')]:
   z=base.copy();z['endpoint']=endpoint;z['pre_mean']=pre[key];z['post_mean']=post[key];z['n_pre']=pre[nkey];z['n_post']=post[nkey];ok=(z.n_pre>0)&(z.n_post>0);z['value']=np.where(ok,z.post_mean-z.pre_mean,np.nan)
   for label in ['0','05']:
    field=('day_warm' if endpoint=='E1' else 'pair_warm')+label;z['warm_pre_'+label]=pre[field];z['warm_post_'+label]=post[field];z['warm_change_'+label]=np.where(ok,post[field]-pre[field],np.nan)
   z['paired_day_change']=np.where(ok,post['paired_day_mean']-pre['paired_day_mean'],np.nan) if endpoint=='E3' else np.nan;z['paired_night_change']=np.where(ok,post['paired_night_mean']-pre['paired_night_mean'],np.nan) if endpoint=='E3' else np.nan
   for st,name in [(pre,'pre'),(post,'post')]:
    z['night_recovered_'+name+'_n']=st['pair_recovered_n'] if endpoint=='E3' else 0;z['night_native_temperature_'+name+'_n']=st['pair_native_temperature_n'] if endpoint=='E3' else 0;z['night_recovery_share_'+name]=st['pair_recovery_share'] if endpoint=='E3' else np.nan
   rows.append(z)
 return pd.concat(rows,ignore_index=True)
def run():
 if (OUT/'V48_EFFECTS_COMPLETE.json').exists():print('REUSE_COMPLETED_EFFECTS',flush=True);return
 previous=OUT/'V48_ANALYSIS_INPUT_SHA256.csv'
 if previous.exists():INPUTS.update({r['path']:r for r in pd.read_csv(previous).to_dict('records')})
 assert (OUT/'V48_METHOD_AND_BASELINE_COMPLETE.json').exists();g=grid();sid=pd.Index(g.site_id);all_e=all_events();ev=events();nextrows=[]
 starts={s:np.sort(pd.to_datetime(q.rapid_start).unique()) for s,q in all_e.groupby('site_id')}
 for r in ev.itertuples():
  v=starts[r.site_id];i=np.searchsorted(v,np.datetime64(r.rapid_start),side='right');nxt=pd.Timestamp(v[i]) if i<len(v) else pd.NaT;nextrows.append(nxt)
 ev['next_frozen_onset']=nextrows;ev['next_onset_rel_SM']=(ev.next_frozen_onset-ev.anchor).dt.days;parquet(ev,OUT/'V48_FROZEN_ANALYSIS_EVENT_REGISTRY.parquet');pieces=[];spatial=[];old_diag=OUT/'V48_CORRECTION_EVENT_DEPENDENCY_COUNTS.csv';diagnostics=pd.read_csv(old_diag).to_dict('records') if old_diag.exists() else []
 for y in range(2001,2025):
  e=ev[ev.year.eq(y)].copy().reset_index(drop=True);dest=OUT/f'event_chunks/{y}';dest.mkdir(parents=True,exist_ok=True)
  if (dest/'complete.json').exists():continue
  lo=max(pd.Timestamp('2001-01-01'),e.anchor.min()-pd.Timedelta(days=31));hi=min(pd.Timestamp('2025-02-28'),e.anchor.max()+pd.Timedelta(days=61));cols=sid.get_indexer(e.site_id);rel=np.arange(-30,61);cut=e.next_onset_rel_SM.fillna(np.inf).to_numpy();yearparts=[];keyparts=[]
  for src in ['TERRA','AQUA']:
   print('EFFECTS_YEAR_SOURCE',y,src,len(e),flush=True);dates,D,_,_,DF=load_period(src,'day',lo,hi,sid);dates2,N,R,NS,NF=load_period(src,'night',lo,hi,sid);assert dates.equals(dates2);idx=(e.anchor-lo).dt.days.to_numpy()[:,None]+rel;inside=(idx>=0)&(idx<len(dates));ix=np.clip(idx,0,len(dates)-1);day=D[ix,cols[:,None]];night=N[ix,cols[:,None]];recovery=R[ix,cols[:,None]];native=NS[ix,cols[:,None]];day[~inside]=np.nan;night[~inside]=np.nan
   diagnostics.append(dict(year=y,source=src,events=len(e),affected_baseline_day_references=int((DF[ix,cols[:,None]]&inside&np.isfinite(day)).sum()),affected_baseline_night_references=int((NF[ix,cols[:,None]]&inside&np.isfinite(night)).sum())))
   day=day.astype(float);night=night.astype(float);mainst=stages(day,night,recovery,native,rel,cut);main=source_effects(e,src,mainst,'MAIN_PHYSICAL_DAY');yearparts.append(main)
   cens=source_effects(e,src,stages(day,night,recovery,native,rel,cut,censor=True),'BEFORE_NEXT_FROZEN_ONSET');yearparts.append(cens)
   off=int(src=='AQUA');cyidx=np.clip(idx+off,0,len(dates)-1);cyN=N[cyidx,cols[:,None]];cyR=R[cyidx,cols[:,None]];cyNS=NS[cyidx,cols[:,None]];cyN[(idx+off<0)|(idx+off>=len(dates))]=np.nan
   cyc=source_effects(e,src,stages(day,cyN,cyR,cyNS,rel,cut,cycle=bool(off)),'THERMAL_CYCLE_SENSITIVITY');yearparts.append(cyc[cyc.endpoint.eq('E3')])
   # Persist actual physical-day pair references, not adjacent-day supports.
   pair_records=[]
   for phase,(a,b) in PHASES.items():
    valid=np.isfinite(day)&np.isfinite(night)&((rel>=a)&(rel<=b))[None,:];ei,ri=np.where(valid);pdts=pd.DatetimeIndex(e.anchor.iloc[ei])+pd.to_timedelta(rel[ri],unit='D');pair_records.append(pd.DataFrame(dict(event_id=e.event_id.to_numpy()[ei],site_id=e.site_id.to_numpy()[ei],source=src,phase=phase,physical_date=pdts.to_numpy(),day_source_date=pdts.to_numpy(),night_source_date=(pdts-pd.to_timedelta(off,unit='D')).to_numpy(),relative_day=rel[ri],day_anomaly_C=day[ei,ri],night_anomaly_C=night[ei,ri],D_C=night[ei,ri]-day[ei,ri],night_recovery_share=recovery[ei,ri],night_native_temperature_available=native[ei,ri])))
   parquet(pd.concat(pair_records,ignore_index=True),dest/f'{src}_ACTUAL_PHYSICAL_PAIRS.parquet')
   for phase in POST:
    q=main[main.endpoint.eq('E3')&main.phase.eq(phase)];eligible=q.value.notna().to_numpy();a,b=PHASES[phase];mask=np.isfinite(day)&np.isfinite(night)&eligible[:,None]&(((rel>=-30)&(rel<=-6))|((rel>=a)&(rel<=b)))[None,:];ei,ri=np.where(mask);pdts=(pd.DatetimeIndex(e.anchor.iloc[ei])+pd.to_timedelta(rel[ri],unit='D')).to_numpy(dtype='datetime64[D]').astype(np.int64);keys=cols[ei].astype(np.int64)*1000000+pdts*2+int(src=='AQUA');keyparts.append(pd.DataFrame(dict(phase=phase,key=np.unique(keys))))
   del D,N,R,NS,DF,NF
  parquet(pd.concat(yearparts,ignore_index=True),dest/'SATELLITE_EFFECTS.parquet');parquet(pd.concat(keyparts,ignore_index=True),dest/'SPATIAL_UNIQUE_PAIR_KEYS.parquet');save(diagnostics,'V48_CORRECTION_EVENT_DEPENDENCY_COUNTS.csv');ledger('V48_ANALYSIS_INPUT_SHA256.csv');js(dict(status='COMPLETE',year=y,events=len(e)),dest/'complete.json')
 chunks=[read(p) for p in sorted((OUT/'event_chunks').glob('*/SATELLITE_EFFECTS.parquet'))];d=pd.concat(chunks,ignore_index=True);parquet(d,OUT/'V48_ALL_SATELLITE_EFFECTS.parquet')
 main=d[d.variant.eq('MAIN_PHYSICAL_DAY')];avgcols=['value','pre_mean','post_mean','warm_pre_0','warm_post_0','warm_change_0','warm_pre_05','warm_post_05','warm_change_05','paired_day_change','paired_night_change'];valid=main[main.value.notna()];avg=valid.groupby(['event_id','site_id','year','pilot_group','endpoint','phase'])[avgcols].mean().reset_index();avg['source']='ALL_SENSORS_EVENT_EQUAL';avg['variant']='MAIN_PHYSICAL_DAY';counts=valid.groupby(['event_id','endpoint','phase']).agg(n_sensors=('source','nunique'),n_pre=('n_pre','sum'),n_post=('n_post','sum')).reset_index();avg=avg.merge(counts,on=['event_id','endpoint','phase'],validate='one_to_one');full=pd.concat([main,avg],ignore_index=True)
 for endpoint in ['E1','E3']:parquet(full[full.endpoint.eq(endpoint)],OUT/f'V48_{endpoint}_EVENT_LEVEL.parquet')
 ledger('V48_ANALYSIS_INPUT_SHA256.csv');js(dict(status='COMPLETE',scientific_events=len(ev),E1_definition='unilateral day post-pre',E3_definition='same physical day paired night-day post-pre',C0_E2_estimated=False,models_trained=0),OUT/'V48_EFFECTS_COMPLETE.json');print('ACTUAL_EFFECTS_COMPLETE',flush=True)
if __name__=='__main__':run()
