# coding: utf-8
from common_v412 import *
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
import joblib,argparse
LGB=runtime();THREADS=3
def metrics(y,p):return dict(R2=float(r2_score(y,p)) if len(y)>1 and np.var(y)>0 else np.nan,RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),n_events=len(y),target_variance=float(np.var(y)),target_mean=float(np.mean(y)))
def preprocess(q,cols):
 with warnings.catch_warnings():warnings.simplefilter('ignore');median=np.nanmedian(q[cols].to_numpy(float),axis=0)
 median=np.where(np.isfinite(median),median,0.);cat=[cols.index('lc_prior_igbp_mode')]
 median[cat[0]]=float(q.lc_prior_igbp_mode.mode().iloc[0]) if q.lc_prior_igbp_mode.notna().any() else 0.;return dict(features=cols,median=median,cat=cat)
def transform(q,prep):
 x=q[prep['features']].to_numpy(float);return np.where(np.isfinite(x),x,prep['median'])
def load(dest):return LGB.Booster(model_str=(dest/'model.txt').read_text(encoding='utf-8')),joblib.load(dest/'preprocessor.joblib')
def make(params,iteration):return LGB.LGBMRegressor(**params,n_estimators=int(iteration),n_jobs=THREADS,random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)
def matrix(target):
 parent=parent_target(target);d=read(V411/'V411_EVENT_PHYSICAL_FEATURES.parquet');p=read(OUT/'V412_FROZEN_PROCESS_MATRIX.parquet');d=d[d['target_'+parent].notna()].merge(p[p.endpoint.eq(parent)].drop(columns='endpoint'),on='event_id',validate='one_to_one')
 if target.endswith('_COMPONENT'):
  c=read(OUT/'V412_DAY_NIGHT_COMPONENT_EVENT_DATA.parquet').set_index('event_id');d['Y']=d.event_id.map(c[target])
 else:d['Y']=d['target_'+target]
 assert d.Y.notna().all() and d.event_id.is_unique;return d.set_index('event_id',drop=False)
def fit_one(q,target,cfg,variant,cols):
 dest=OUT/f'models/{target}/{cfg["job"]}/{variant}';cache=dest/'evaluation.json'
 if cache.exists():return
 ids=read(OUT/f'frozen_splits/{cfg["parent"]}/{cfg["job"]}.parquet');tr=q.loc[ids.loc[ids.role.eq('train'),'event_id']];te=q.loc[ids.loc[ids.role.eq('test'),'event_id']];dest.mkdir(exist_ok=True,parents=True);reused=target in ['E1','E3','E2'] and variant=='B0' and not cfg['job'].startswith('rolling');prep=preprocess(tr,cols)
 if reused:
  source=Path(cfg['source_A']);old=read(source/'predictions.parquet').set_index('event_id');assert np.array_equal(te.Y,old.loc[te.event_id,'observed']);p=old.loc[te.event_id,'predicted'].to_numpy();oldprep=joblib.load(reg(source/'preprocessor.joblib'));assert oldprep['features']==cols and np.array_equal(oldprep['median'],prep['median']);(dest/'model.txt').write_bytes(reg(source/'model.txt').read_bytes());joblib.dump(prep,dest/'preprocessor.joblib');js(dict(source=str(source),model_sha256=sha(source/'model.txt'),predictions_reused_exactly=True),dest/'REUSED_V411_B0.json');train_score=None
 else:
  fit=make(cfg['parameters'],cfg['iteration']);fit.fit(transform(tr,prep),tr.Y,categorical_feature=prep['cat']);p=fit.predict(transform(te,prep),num_threads=THREADS);(dest/'model.txt').write_text(fit.booster_.model_to_string(),encoding='utf-8');joblib.dump(prep,dest/'preprocessor.joblib');train_score=metrics(tr.Y,fit.predict(transform(tr,prep),num_threads=THREADS))
 pred=te[['event_id','site_id','event_year','block_200km']].copy();pred['observed']=te.Y.to_numpy();pred['predicted']=p;pred['residual']=pred.observed-p;pred['target']=target;pred['cohort']=cfg['parent'];pred['model']=variant;pred['job']=cfg['job'];pred['validation']='spatial' if cfg['job'].startswith('spatial') else 'temporal_reused' if cfg['job'].startswith('temporal') else 'rolling_development';parquet(pred.reset_index(drop=True),dest/'predictions.parquet');parquet(ids,dest/'split_ids.parquet');meta=dict(target=target,cohort=cfg['parent'],model=variant,job=cfg['job'],validation=pred.validation.iloc[0],parameters=cfg['parameters'],iteration=cfg['iteration'],n_features=len(cols),features=cols,n_train=len(tr),n_train_sites=tr.site_id.nunique(),n_test_sites=te.site_id.nunique(),reused_V411=reused,train_metrics=train_score,test_metrics=metrics(te.Y,p));js(meta,cache)
 if variant=='B0' and cfg['job'].startswith('rolling') and target in ['E1','E3','E2']:
  old=read(Path(cfg['historical_B0_prediction'])).set_index('event_id');err=float(np.max(np.abs(p-old.loc[te.event_id,'predicted'].to_numpy())));assert err<1e-9,err;js(dict(max_prediction_difference=err,precision=1e-9,status='REPRODUCED_FROZEN_V411_ROLLING_B0'),dest/'V411_ROLLING_REPLICATION.json')
 if variant=='B4' and target in ['E1','E3','E2'] and 'source_B4' in cfg:
  source=Path(cfg['source_B4']);legacyfit=LGB.Booster(model_str=reg(source/'model.txt').read_text(encoding='utf-8'));lp=joblib.load(reg(source/'preprocessor.joblib'));assert lp['features']==cols;previous=read(source/'predictions.parquet').set_index('event_id');replay=legacyfit.predict(transform(te,lp),num_threads=THREADS);error=float(np.max(np.abs(replay-previous.loc[te.event_id,'predicted'].to_numpy())));assert error<1e-9;js(dict(target=target,job=cfg['job'],input_columns_identical=True,maximum_imputation_difference=float(np.max(np.abs(lp['median']-prep['median']))),legacy_prediction_replay_error=error,legacy_iteration=cfg['legacy_B4_iteration'],new_fixed_iteration=cfg['iteration'],same_tree_count=cfg['legacy_B4_iteration']==cfg['iteration'],new_vs_legacy_mean_absolute_prediction_difference=float(np.mean(np.abs(p-replay))),new_metrics=metrics(te.Y,p),legacy_metrics=metrics(te.Y,replay),interpretation='new fixed-A-capacity B4; legacy B4 has same features and A parameter family but its own internally selected tree count; not relabeled historical results',legacy_model_path=str(source),legacy_model_sha256=sha(source/'model.txt')),dest/'LEGACY_B4_REPLAY_AUDIT.json')
 print('MODEL_COMPLETE',target,cfg['job'],variant,meta['test_metrics'],flush=True)
def run(target):
 assert (OUT/'V412_PREPARATION_COMPLETE.json').exists();q=matrix(target);models=json.loads((OUT/'V412_MODEL_FEATURES.json').read_text(encoding='utf-8-sig'));configs=json.loads((OUT/'V412_FROZEN_CAPACITY_AND_SPLITS.json').read_text(encoding='utf-8-sig'));variants=['B0','B1','B2','B3','B4']+(['BW','BE'] if target in ['E1','E3','E2'] else [])
 for cfg in configs:
  if cfg['parent']!=parent_target(target):continue
  for variant in variants:fit_one(q,target,cfg,variant,models[variant])
 ledger(f'V412_{target}_MODEL_INPUT_SHA256.csv');js(dict(status='COMPLETE',target=target,events=len(q),models=len(variants)*8,new_hyperparameter_search=False),OUT/f'V412_{target}_MODELS_COMPLETE.json')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--target',required=True);args=ap.parse_args();run(args.target)

