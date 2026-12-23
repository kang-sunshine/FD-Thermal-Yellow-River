# coding: utf-8
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v411 import *
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
import joblib,tempfile,argparse,time
LGB=runtime()
from catboost import CatBoostRegressor
THREADS=3
FIXED=dict(learning_rate=.035,num_leaves=15,min_child_samples=100,reg_lambda=10.,reg_alpha=1.,colsample_bytree=.9,subsample=.9,subsample_freq=1)
def metrics(y,p):return dict(R2=float(r2_score(y,p)) if len(y)>1 and np.var(y)>0 else np.nan,RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),n_test=len(y))
def medfit(a):
 with warnings.catch_warnings():warnings.simplefilter('ignore');m=np.nanmedian(a,axis=0)
 return np.where(np.isfinite(m),m,0.)
def prepfit(q,cols):
 med=medfit(q[cols].to_numpy(float));cat=[cols.index('lc_prior_igbp_mode')] if 'lc_prior_igbp_mode' in cols else []
 if cat:med[cat[0]]=float(q.lc_prior_igbp_mode.mode().iloc[0]) if q.lc_prior_igbp_mode.notna().any() else 0
 return dict(features=cols,median=med,cat=cat)
def transform(q,prep,algorithm):
 x=q[prep['features']].to_numpy(float);x=np.where(np.isfinite(x),x,prep['median'])
 if algorithm=='CAT':
  x=pd.DataFrame(x,columns=prep['features'])
  for j in prep['cat']:x.iloc[:,j]=x.iloc[:,j].astype(int).astype(str)
 return x
def make(algorithm,params,iterations):
 if algorithm=='LGB':return LGB.LGBMRegressor(**params,n_estimators=iterations,n_jobs=THREADS,random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)
 return CatBoostRegressor(**params,iterations=iterations,thread_count=THREADS,random_seed=SEED,loss_function='RMSE',verbose=False,allow_writing_files=False,border_count=32,one_hot_max_size=32,boosting_type='Plain',bootstrap_type='Bernoulli',subsample=.8,rsm=.8)
def fit_early(q,valid,cols,end,algorithm,params,cap,patience=80):
 prep=prepfit(q,cols);fit=make(algorithm,params,cap);x=transform(q,prep,algorithm);xv=transform(valid,prep,algorithm)
 if algorithm=='LGB':fit.fit(x,q['target_'+end],categorical_feature=prep['cat'],eval_set=[(xv,valid['target_'+end])],callbacks=[LGB.early_stopping(patience,verbose=False)])
 else:fit.fit(x,q['target_'+end],cat_features=prep['cat'],eval_set=(xv,valid['target_'+end]),early_stopping_rounds=patience,use_best_model=True)
 iteration=int(fit.best_iteration_ or cap) if algorithm=='LGB' else int(fit.get_best_iteration()+1);return fit,prep,max(1,iteration)
def predict(fit,q,prep,algorithm):
 x=transform(q,prep,algorithm)
 return fit.predict(x,thread_count=THREADS) if algorithm=='CAT' else fit.predict(x,num_threads=THREADS)
def save_model(fit,prep,algorithm,dest):
 dest.mkdir(exist_ok=True,parents=True);joblib.dump(prep,dest/'preprocessor.joblib')
 if algorithm=='LGB':(dest/'model.txt').write_text(fit.booster_.model_to_string(),encoding='utf-8')
 else:
  with tempfile.TemporaryDirectory(prefix='fd411_') as tmp:
   p=Path(tmp)/'model.cbm';fit.save_model(str(p));(dest/'model.cbm').write_bytes(p.read_bytes())
def load_model(dest,algorithm):
 prep=joblib.load(dest/'preprocessor.joblib')
 if algorithm=='LGB':fit=LGB.Booster(model_str=(dest/'model.txt').read_text(encoding='utf-8'))
 else:fit=CatBoostRegressor().load_model(blob=(dest/'model.cbm').read_bytes())
 return fit,prep
def candidates(algorithm):
 rng=np.random.default_rng(SEED+117);out=[]
 for k in range(12):
  lr=float(np.exp(rng.uniform(np.log(.01 if algorithm=='LGB' else .02),np.log(.1))))
  if algorithm=='LGB':
   depth=[3,4,5,6,7,8,9,10,-1,4,6,8][k];leaves=min([7,15,31,63][k%4],2**depth if depth>0 else 63);par=dict(learning_rate=lr,num_leaves=leaves,max_depth=depth,min_child_samples=[30,60,100,150,250,500][k%6],colsample_bytree=float(rng.uniform(.65,1)),subsample=float(rng.uniform(.65,1)),subsample_freq=1,reg_alpha=float(rng.uniform(0,20)),reg_lambda=float(rng.uniform(0,20)))
  else:par=dict(depth=[4,6,8][k%3],learning_rate=lr,l2_leaf_reg=float(rng.uniform(3,30)),random_strength=float(rng.uniform(.2,2)))
  out.append(par)
 return out
def purge_temporal(q,cutoff,test,refs,end):
 tr=q[q.event_year.le(cutoff)].copy()
 if end!='E2':return tr[tr.anchor.add(pd.Timedelta(days=10)).lt(pd.Timestamp(f'{cutoff+1}-01-01'))]
 keys=set(refs.loc[refs.event_id.isin(test.event_id),'observation_key']);bad=set(refs.loc[refs.physical_date.ge(f'{cutoff+1}-01-01')|refs.observation_key.isin(keys),'event_id']);return tr[~tr.event_id.isin(bad)]
def inner_eval(train,cols,end,algorithm,params,cap,dest,stage,refs,rolling=False,sample=None):
 cache=dest/'result.json'
 if cache.exists():return json.loads(cache.read_text())
 start=time.time();s=train
 if sample and len(s)>sample:s=s.iloc[np.sort(np.random.default_rng(SEED+177).choice(len(s),sample,replace=False))]
 rows=[];iterations=[]
 for fold,(itr,iv) in enumerate(GroupKFold(3).split(s,groups=s.block_200km),1):
  a=s.iloc[itr];b=s.iloc[iv];fit,prep,it=fit_early(a,b,cols,end,algorithm,params,cap);p=predict(fit,b,prep,algorithm);iterations.append(it);rows.append(dict(inner_validation='spatial',inner_fold=fold,iteration=it,**metrics(b['target_'+end],p)))
  parquet(pd.concat([a[['event_id']].assign(role='train'),b[['event_id']].assign(role='early_stop')]),dest/f'inner_{fold}_ids.parquet')
 # Rolling periods belong to historical DEVELOPMENT only and select the final locked configuration.
 if rolling:
  for cutoff,lo,hi in [(2014,2015,2017),(2017,2018,2020)]:
   b=train[train.event_year.between(lo,hi)];a=purge_temporal(train,cutoff,b,refs,end)
   itrain,ival=next(GroupKFold(3).split(a,groups=a.block_200km));early,prep,it=fit_early(a.iloc[itrain],a.iloc[ival],cols,end,algorithm,params,cap);prep=prepfit(a,cols);fit=make(algorithm,params,it)
   if algorithm=='LGB':fit.fit(transform(a,prep,algorithm),a['target_'+end],categorical_feature=prep['cat'])
   else:fit.fit(transform(a,prep,algorithm),a['target_'+end],cat_features=prep['cat'])
   p=predict(fit,b,prep,algorithm);rows.append(dict(inner_validation='rolling_development',inner_fold=f'{cutoff}_to_{lo}_{hi}',iteration=it,**metrics(b['target_'+end],p)));r=b[['event_id','site_id','event_year','block_200km']].copy();r['observed']=b['target_'+end].to_numpy();r['predicted']=p;parquet(r,dest/f'rolling_{cutoff}_predictions.parquet');parquet(pd.concat([a[['event_id']].assign(role='train'),b[['event_id']].assign(role='development_validation')]),dest/f'rolling_{cutoff}_ids.parquet')
 spatial=np.sqrt(np.average([r['RMSE']**2 for r in rows if r['inner_validation']=='spatial'],weights=[r['n_test'] for r in rows if r['inner_validation']=='spatial']));rolls=[r for r in rows if r['inner_validation']=='rolling_development'];rr=np.sqrt(np.average([r['RMSE']**2 for r in rolls],weights=[r['n_test'] for r in rolls])) if rolls else spatial;result=dict(status='COMPLETE',stage=stage,algorithm=algorithm,parameters=params,screen_sample_events=len(s),cap=cap,selection_RMSE=float((spatial+rr)/2),spatial_RMSE=float(spatial),rolling_RMSE=float(rr),iteration=int(np.median(iterations)),seconds=time.time()-start,rows=rows);js(result,cache);return result
def tune(train,cols,end,algorithm,dest,refs,rolling=False):
 lock=dest/'selected.json'
 if lock.exists():return json.loads(lock.read_text())
 screen=[]
 for k,par in enumerate(candidates(algorithm)):
  r=inner_eval(train,cols,end,algorithm,par,400,dest/f'screen_{k:02d}','SCREEN_400',refs,sample=3600 if end=='E2' else 6000);screen.append((r['selection_RMSE'],k,par));print('SCREEN',end,algorithm,dest.parent.name,k,r['selection_RMSE'],flush=True)
 top=sorted(screen)[:2];full=[]
 for _,k,par in top:
  r=inner_eval(train,cols,end,algorithm,par,5000 if algorithm=='LGB' else 4000,dest/f'promoted_{k:02d}','PROMOTED_FULL_3FOLD',refs,rolling=rolling);full.append(dict(candidate=k,**r))
 full=sorted(full,key=lambda r:r['selection_RMSE']);js(dict(selected=full[0],runner_up=full[1],selected_without_outer_targets=True,rolling_used=rolling),lock);return json.loads(lock.read_text())
def final_fit(train,test,cols,end,algorithm,params,it,dest,metadata):
 cache=dest/'evaluation.json'
 if cache.exists():return
 prep=prepfit(train,cols);fit=make(algorithm,params,it)
 if algorithm=='LGB':fit.fit(transform(train,prep,algorithm),train['target_'+end],categorical_feature=prep['cat'])
 else:fit.fit(transform(train,prep,algorithm),train['target_'+end],cat_features=prep['cat'])
 ph=predict(fit,test,prep,algorithm);trp=predict(fit,train,prep,algorithm);save_model(fit,prep,algorithm,dest);p=test[['event_id','site_id','event_year','block_200km','audit_E2_MIN3']].copy();p['observed']=test['target_'+end].to_numpy();p['predicted']=ph;p['residual']=p.observed-p.predicted
 for k,v in metadata.items():p[k]=v
 parquet(p,dest/'predictions.parquet');parquet(pd.concat([train[['event_id','site_id','event_year','block_200km']].assign(role='train'),test[['event_id','site_id','event_year','block_200km']].assign(role='test')]),dest/'split_ids.parquet');js(dict(**metadata,algorithm=algorithm,n_train=len(train),n_train_sites=train.site_id.nunique(),n_test_sites=test.site_id.nunique(),iteration=it,parameters=params,features=cols,training=metrics(train['target_'+end],trp),test=metrics(test['target_'+end],ph),model_path=str(dest)),cache);print('FINAL_FIT',end,metadata['validation'],metadata['fold'],metadata['model'],metrics(test['target_'+end],ph),flush=True)
def run(end,only_job=None):
 assert (OUT/'V411_SUPPORT_VERIFIED.json').exists()
 d=read(OUT/'V411_EVENT_PHYSICAL_FEATURES.parquet');q=d[d['target_'+end].notna()].reset_index(drop=True);sets=json.loads((OUT/'V411_FEATURE_SETS.json').read_text());process=read(OUT/'V411_TRACK_B_PROCESS_FEATURES.parquet');q=q.merge(process[process.endpoint.eq(end)].drop(columns='endpoint'),on='event_id',validate='one_to_one');bcols=sets['P1']+[c for c in q if c.startswith('process_')];refs=pd.concat([read(V49/f'event_chunks/{s}/ACTUAL_COMMON_DATE_REFERENCES.parquet',columns=['event_id','physical_date','observation_key']) for s in ['TERRA','AQUA']],ignore_index=True);jobs=[]
 for fold,(tr,te) in enumerate(GroupKFold(5).split(q,groups=q.block_200km),1):jobs.append(('spatial',str(fold),q.iloc[tr].copy(),q.iloc[te].copy()))
 test=q[q.event_year.ge(2021)];train=purge_temporal(q,2020,test,refs,end);jobs.append(('temporal_reused','FORWARD',train,test))
 for mode,fold,train,test in jobs:
  if only_job is not None and only_job!=mode+'_'+fold:continue
  root=OUT/f'models/{end}/{mode}_{fold}';rolling=mode=='temporal_reused';meta=dict(endpoint=end,validation=mode,fold=fold)
  if not rolling:assert not set(train.block_200km)&set(test.block_200km)
  else:
   assert train.event_year.le(2020).all() and test.event_year.ge(2021).all()
   if end=='E2':assert len(train)==len(q[q.event_year.le(2020)])-_fd_config.expected("e2_development_exclusions")
  # Isolate feature addition under the exact old fixed hyperparameter family and early-stop rule.
  itrain,ival=next(GroupKFold(5).split(train,groups=train.block_200km));_,_,it=fit_early(train.iloc[itrain],train.iloc[ival],sets['P1'],end,'LGB',FIXED,1000,patience=50);final_fit(train,test,sets['P1'],end,'LGB',FIXED,it,root/'A_P1_FIXED',dict(**meta,track='A',model='A_P1_FIXED'))
  for algorithm in ['LGB','CAT']:
   selection=tune(train,sets['P1'],end,algorithm,OUT/f'tuning/{end}/{mode}_{fold}/{algorithm}',refs,rolling=rolling);selected=selection['selected'];par=selected['parameters'];it=selected['iteration'];model='A_P1_'+algorithm;final_fit(train,test,sets['P1'],end,algorithm,par,it,root/model,dict(**meta,track='A',model=model));runner=selection['runner_up'];final_fit(train,test,sets['P1'],end,algorithm,runner['parameters'],runner['iteration'],root/(model+'_RANK2'),dict(**meta,track='A',model=model+'_RANK2'))
   # Track B reuses the independently selected Track A parameter family; B early stopping is training-only.
   ib=inner_eval(train,bcols,end,algorithm,par,5000 if algorithm=='LGB' else 4000,OUT/f'tuning/{end}/{mode}_{fold}/{algorithm}_TRACK_B','B_FIXED_A_PARAMS',refs);final_fit(train,test,bcols,end,algorithm,par,ib['iteration'],root/('B_P1_'+algorithm),dict(**meta,track='B',model='B_P1_'+algorithm))
   if algorithm=='LGB':
    # Factorial transfer control plus location/year ablations, without outer-score selection.
    for label,cols in [('A_P0_LGB_TUNED_TRANSFER',sets['P0']),('A_P1_NO_YEAR',sets['P1_NO_YEAR']),('A_P1_NO_GEO',sets['P1_NO_GEO'])]:
     re=inner_eval(train,cols,end,'LGB',par,5000,OUT/f'tuning/{end}/{mode}_{fold}/{label}','CONTROL_FIXED_SELECTED_PARAMS',refs);final_fit(train,test,cols,end,'LGB',par,re['iteration'],root/label,dict(**meta,track='A',model=label))
 ledger(f'V411_{end}_{only_job or "ALL"}_MODEL_INPUT_SHA256.csv');labels=['A_P1_FIXED','A_P1_LGB','A_P1_LGB_RANK2','B_P1_LGB','A_P0_LGB_TUNED_TRANSFER','A_P1_NO_YEAR','A_P1_NO_GEO','A_P1_CAT','A_P1_CAT_RANK2','B_P1_CAT'];complete=all((OUT/f'models/{end}/{mode}_{fold}/{label}/evaluation.json').exists() for mode,fold,_,_ in jobs for label in labels)
 if complete and not (OUT/f'V411_{end}_MODELS_COMPLETE.json').exists():
  try:fd=os.open(str(OUT/f'V411_{end}_complete.lock'),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
  except FileExistsError:pass
  else:os.close(fd);js(dict(status='COMPLETE',endpoint=end,outer_jobs=6),OUT/f'V411_{end}_MODELS_COMPLETE.json')
 if only_job:js(dict(status='COMPLETE',endpoint=end,job=only_job),OUT/f'V411_{end}_{only_job}_JOB_COMPLETE.json')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--endpoint',required=True);parser.add_argument('--job');args=parser.parse_args();run(args.endpoint,args.job)
