# coding: utf-8
from common_v412 import *
from models_v412 import matrix,load,transform,metrics
import warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
def group(c):
 s=c.lower()
 if c.startswith('process_'):
  if any(k in s for k in ['t2m_c','tmax_c','tmin_c']):return 'CONCURRENT_TEMPERATURE'
  if any(k in s for k in ['swdown','netsw','netlw','netrad']):return 'CONCURRENT_RADIATION'
  if 'rootsm' in s:return 'CONCURRENT_ROOTSM_PENTAD_PROXY'
  if 'vpd' in s or 'td2m' in s:return 'CONCURRENT_HUMIDITY_VPD'
  if 'precip' in s:return 'CONCURRENT_PRECIPITATION'
  return 'CONCURRENT_FLUX_WIND'
 if '_x_' in s:return 'ANTECEDENT_JOINT_INTERACTIONS'
 if c.startswith('lc_prior_'):return 'ANTECEDENT_LANDCOVER'
 if 'rootsm' in s or 'deficit' in s or c in ['phys_development_min_prior_percentile','phys_recovery_observed_slope']:return 'ANTECEDENT_ROOTSM'
 if 'vpd' in s or 'hot_dry' in s:return 'ANTECEDENT_ATMOSPHERIC_DRYNESS'
 if 'precip' in s:return 'ANTECEDENT_PRECIPITATION'
 if any(k in s for k in ['swdown','netsw','netlw','netrad']):return 'ANTECEDENT_RADIATION'
 if any(k in s for k in ['latent','sensible','wind','bowen']):return 'ANTECEDENT_FLUX_WIND'
 if any(k in s for k in ['tmax','tmin','t2m','td2m']):return 'ANTECEDENT_TEMPERATURE'
 if c.startswith(('dev_','state_')):return 'ANTECEDENT_DEVELOPMENT_STATE'
 return 'SEASON_YEAR_GEOGRAPHY'
def refresh(q):
 q=q.copy();q['phys_RootSM_x_SW']=q.pre_RootSM_32*q.pre_swdown_Wm2_32;q['phys_RootSM_x_VPD']=q.pre_RootSM_32*q.pre_vpd_hourly_mean_kPa_32;q['phys_VPD_x_SW']=q.pre_vpd_hourly_mean_kPa_32*q.pre_swdown_Wm2_32
 for lc in ['forest','grass','crop_mosaic','shrub']:q[f'phys_{lc}_x_SW']=q[f'lc_prior_{lc}_fraction']*q.pre_swdown_Wm2_32;q[f'phys_{lc}_x_RootSM']=q[f'lc_prior_{lc}_fraction']*q.pre_RootSM_32
 return q
def pred(fit,q,prep):return fit.predict(transform(q,prep),num_threads=3)
def run(target):
 q=matrix(target);perm=[];ale=[];parent=parent_target(target)
 for fold in range(1,6):
  job=f'spatial_{fold}';ids=read(OUT/f'frozen_splits/{parent}/{job}.parquet');train=q.loc[ids.loc[ids.role.eq('train'),'event_id']];test=q.loc[ids.loc[ids.role.eq('test'),'event_id']];rng=np.random.default_rng(SEED+fold);si=np.sort(rng.choice(len(test),min(2000,len(test)),replace=False));test=test.iloc[si];sample=OUT/f'interpretation_samples/{parent}/{job}.parquet'
  if sample.exists():assert test.event_id.tolist()==read(sample).event_id.tolist()
  else:parquet(test[['event_id']].reset_index(drop=True),sample)
  for model in ['B0','B3','B4']:
   dest=OUT/f'models/{target}/{job}/{model}';cache=OUT/f'interpretation/{target}/{job}_{model}.parquet'
   if cache.exists():
    r=read(cache);perm.append(r[r.record_type.eq('PERMUTATION')]);ale.append(r[~r.record_type.eq('PERMUTATION')]);continue
   fit,prep=load(dest);cols=prep['features'];base=metrics(test.Y,pred(fit,test,prep))['RMSE'];records=[]
   for g in sorted(set(group(c) for c in cols)):
    cc=[c for c in cols if group(c)==g]
    for repeat in range(3):
     seed=SEED+fold*100+int(hashlib.sha256(g.encode()).hexdigest()[:8],16)+repeat;rng=np.random.default_rng(seed);order=rng.permutation(len(test));x=test.copy();x[cc]=test.iloc[order][cc].to_numpy();delta=metrics(test.Y,pred(fit,x,prep))['RMSE']-base;records.append(dict(record_type='PERMUTATION',target=target,model=model,fold=fold,group=g,repeat=repeat+1,n_events=len(test),baseline_RMSE=base,delta_RMSE=delta,method='marginal joint group permutation on common heldout sample; nonadditive, not causal'))
   vars=['pre_RootSM_32','pre_vpd_hourly_mean_kPa_32'] if model=='B0' else ['process_t2m_C_change','process_swdown_Wm2_change']+(['process_RootSM_change','process_vpd_hourly_mean_kPa_change','process_latent_down_Wm2_change','process_sensible_down_Wm2_change'] if model=='B4' else [])
   def bins(c,k):
    e=np.unique(train[c].dropna().quantile(np.linspace(0,1,k+1)).to_numpy());v=test[c].to_numpy();bi=np.clip(np.searchsorted(e,v,side='right')-1,0,len(e)-2);valid=np.isfinite(v)&(v>=e[0])&(v<=e[-1]);return e,v,bi,valid
   for c in vars:
    e,v,bi,valid=bins(c,8);count=[];delta=[]
    for i in range(len(e)-1):
     x=test[(bi==i)&valid].copy();count.append(len(x))
     if not len(x):delta.append(np.nan);continue
     a=x.copy();b=x.copy();a[c]=e[i];b[c]=e[i+1];delta.append(float(np.mean(pred(fit,refresh(b),prep)-pred(fit,refresh(a),prep))))
    count=np.array(count);delta=np.array(delta);acc=delta.cumsum()-delta/2;center=np.average(acc,weights=count) if np.isfinite(acc).all() else np.nan
    for i in range(len(count)):records.append(dict(record_type='ALE1',target=target,model=model,fold=fold,feature=c,bin=i,x_low=e[i],x_high=e[i+1],x=(e[i]+e[i+1])/2,n_events=int(count[i]),local_difference=delta[i],ALE=acc[i]-center,supported=bool(np.isfinite(acc[i]-center)),method='outer train quantiles; deterministic antecedent interactions recomputed; no missing-cell filling'))
   if model=='B4':
    for a,b in [('process_t2m_C_change','process_swdown_Wm2_change'),('process_RootSM_change','process_swdown_Wm2_change')]:
     ae,av,ai,ak=bins(a,4);be,bv,bi,bk=bins(b,4);na=len(ae)-1;nb=len(be)-1;diff=np.full((na,nb),np.nan);count=np.zeros((na,nb),int)
     for i in range(na):
      for j in range(nb):
       x=test[(ai==i)&(bi==j)&ak&bk].copy();count[i,j]=len(x)
       if len(x)<20:continue
       pp=[]
       for aa,bb in [(ae[i+1],be[j+1]),(ae[i],be[j+1]),(ae[i+1],be[j]),(ae[i],be[j])]:xx=x.copy();xx[a]=aa;xx[b]=bb;pp.append(pred(fit,xx,prep))
       diff[i,j]=float(np.mean(pp[0]-pp[1]-pp[2]+pp[3]))
     best=None;area=0
     for i0 in range(na):
      for i1 in range(i0+2,na+1):
       for j0 in range(nb):
        for j1 in range(j0+2,nb+1):
         if (i1-i0)*(j1-j0)>area and np.isfinite(diff[i0:i1,j0:j1]).all():best=(i0,i1,j0,j1);area=(i1-i0)*(j1-j0)
     effects=np.full_like(diff,np.nan)
     if best:
      i0,i1,j0,j1=best;z=diff[i0:i1,j0:j1].cumsum(0).cumsum(1);w=count[i0:i1,j0:j1];rr,cc=np.indices(z.shape);A=np.column_stack([np.eye(z.shape[0])[rr.ravel()],np.eye(z.shape[1])[cc.ravel()]]);weight=np.sqrt(w.ravel());coef=np.linalg.lstsq(A*weight[:,None],z.ravel()*weight,rcond=None)[0];effects[i0:i1,j0:j1]=z-(A@coef).reshape(z.shape)
     for i in range(na):
      for j in range(nb):records.append(dict(record_type='ALE2',target=target,model=model,fold=fold,feature=a,feature2=b,x_low=ae[i],x_high=ae[i+1],y_low=be[j],y_high=be[j+1],n_events=int(count[i,j]),local_difference=diff[i,j],ALE=effects[i,j],supported=bool(np.isfinite(effects[i,j])),method='minimum20 real heldout events per cell; largest fully-supported rectangle selected by counts only; weighted additive margins removed; unsupported NA'))
   r=pd.DataFrame(records);parquet(r,cache);perm.append(r[r.record_type.eq('PERMUTATION')]);ale.append(r[~r.record_type.eq('PERMUTATION')]);print('INTERPRETATION_COMPLETE',target,fold,model,flush=True)
 save(pd.concat(perm,ignore_index=True),f'V412_{target}_PERMUTATION.csv');save(pd.concat(ale,ignore_index=True),f'V412_{target}_ALE.csv');ledger(f'V412_{target}_INTERPRETATION_INPUT_SHA256.csv');js(dict(status='COMPLETE',target=target,common_interpretation_sample=True,maximum_events_per_fold=2000,full_performance_sample_unchanged=True),OUT/f'V412_{target}_INTERPRETATION_COMPLETE.json')
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description='Summarize interpretation for one model target.')
 parser.add_argument('target')
 run(parser.parse_args().target)

