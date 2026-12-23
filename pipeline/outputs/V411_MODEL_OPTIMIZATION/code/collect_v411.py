# coding: utf-8
from common_v411 import *
from optimize_v411 import metrics
from scipy.spatial import cKDTree
def run():
 d=read(OUT/'V411_EVENT_PHYSICAL_FEATURES.parquet');preds=[];folds=[];history=[];rolling=[]
 for p in sorted((OUT/'models').glob('*/*/*/evaluation.json')):
  a=json.loads(p.read_text());r=dict(**{k:a[k] for k in ['endpoint','validation','fold','model','track','algorithm','iteration','n_train','n_train_sites','n_test_sites']},**a['test']);r.update(train_R2=a['training']['R2'],train_RMSE=a['training']['RMSE']);folds.append(r);preds.append(read(p.parent/'predictions.parquet'))
 for p in sorted(list((OUT/'tuning').glob('*/*/*/*/result.json'))+list((OUT/'tuning').glob('*/*/*/result.json'))):
  a=json.loads(p.read_text());rel=p.relative_to(OUT/'tuning').parts;end,job,algo=rel[:3];candidate=rel[3] if len(rel)==5 else 'FIXED_PARAMETER_CONTROL'
  for row in a['rows']:history.append(dict(endpoint=end,outer_job=job,algorithm=a['algorithm'],candidate=candidate,stage=a['stage'],trial_status='COMPLETE',selection_RMSE=a['selection_RMSE'],screen_sample_events=a['screen_sample_events'],cap=a['cap'],seconds=a['seconds'],parameters=json.dumps(a['parameters']),**row))
 for folder in sorted((OUT/'runtime_attempts/CAT_DEFAULT_QUANTIZATION').glob('*/screen_*')):
  p=folder/'result.json';r=json.loads(p.read_text()) if p.exists() else {};completed=len(list(folder.glob('inner_*_ids.parquet')));rows=r.get('rows',[dict(inner_validation='spatial',inner_fold='interrupted_partial_metrics_unavailable')])
  for row in rows:history.append(dict(endpoint=folder.parent.name,outer_job='spatial_1',algorithm='CAT',candidate=folder.name,stage='ARCHIVED_DEFAULT_QUANTIZATION',trial_status='ARCHIVED_COMPLETE_NOT_USED' if p.exists() else 'INTERRUPTED_RUNTIME_ONLY_NOT_USED',n_inner_completed=completed,cap=400,selection_RMSE=r.get('selection_RMSE',np.nan),parameters=json.dumps(r.get('parameters',{})),stop_reason='timing-only fixed quantization amendment before any CatBoost outer evaluation',**row))
 for p in sorted((OUT/'tuning').glob('*/temporal_reused_FORWARD/*/selected.json')):
  a=json.loads(p.read_text());winner=a['selected'];folder=p.parent/f'promoted_{winner["candidate"]:02d}'
  for file in folder.glob('rolling_*_predictions.parquet'):
   z=read(file);cut=int(file.name.split('_')[1]);rolling.append(dict(endpoint=p.parts[-4],algorithm=p.parent.name,model='A_P1_'+p.parent.name,cutoff=cut,validation='rolling_development_used_for_locking',**metrics(z.observed,z.predicted)))
 pred=pd.concat(preds,ignore_index=True);baseline=read(V410/'V410_ALL_HELDOUT_PREDICTIONS.parquet');baseline['track']='A';baseline['model']='P0_'+baseline.model;baseline.validation=baseline.validation.replace({'temporal':'temporal_reused'});pred=pd.concat([pred,baseline],ignore_index=True);parquet(pred,OUT/'V411_ALL_EVENT_PREDICTIONS.parquet');folds=pd.DataFrame(folds);save(folds,'V411_OUTER_FOLD_RESULTS.csv');hist=pd.DataFrame(history);save(hist[hist.algorithm.eq('LGB')],'V411_LIGHTGBM_TUNING_HISTORY.csv');save(hist[hist.algorithm.eq('CAT')],'V411_CATBOOST_TUNING_HISTORY.csv');save(rolling,'V411_ROLLING_DEVELOPMENT_RESULTS.csv');overall=[];yearly=[]
 for (end,track,mode,model),p in pred.groupby(['endpoint','track','validation','model']):
  assert p.event_id.is_unique;overall.append(dict(endpoint=end,track=track,validation=mode,model=model,n_sites=p.site_id.nunique(),**metrics(p.observed,p.predicted)))
  for year,z in p.groupby('event_year'):yearly.append(dict(endpoint=end,track=track,validation=mode,model=model,event_year=year,mean_residual=z.residual.mean(),residual_sd=z.residual.std(),n_sites=z.site_id.nunique(),**metrics(z.observed,z.predicted)))
 result=pd.DataFrame(overall);key=['endpoint','validation'];m0=result[result.model.eq('P0_M0')][key+['R2','RMSE']].rename(columns={'R2':'P0_M0_R2','RMSE':'P0_M0_RMSE'});m3=result[result.model.eq('P0_M3')][key+['R2','RMSE']].rename(columns={'R2':'P0_M3_R2','RMSE':'P0_M3_RMSE'});result=result.merge(m0,on=key).merge(m3,on=key);result['delta_R2_vs_V410_M3']=result.R2-result.P0_M3_R2;result['delta_R2_vs_M0']=result.R2-result.P0_M0_R2;result['delta_RMSE_vs_V410_M3']=result.RMSE-result.P0_M3_RMSE;best=result[result.model.str.startswith('P0_')].groupby(key).R2.max().rename('best_P0_family_R2').reset_index();result=result.merge(best,on=key);result['delta_R2_vs_best_P0_family']=result.R2-result.best_P0_family_R2
 save(result[result.track.eq('A')],'V411_TRACK_A_MODEL_COMPARISON.csv');save(result[result.track.eq('B')],'V411_TRACK_B_MODEL_COMPARISON.csv');save(result[result.validation.eq('spatial')],'V411_SPATIAL_OOF_RESULTS.csv');save(result[result.validation.eq('temporal_reused')],'V411_TEMPORAL_FORWARD_RESULTS.csv');save(yearly,'V411_YEARLY_TEST_RESULTS.csv')
 # Paired block bootstrap differences: same sampled full blocks for all comparisons within endpoint/mode.
 comparisons=[('feature_addition_fixed_family','A_P1_FIXED','P0_M3'),('tuning_fixed_P1_features','A_P1_LGB','A_P1_FIXED'),('feature_addition_fixed_selected_parameter_family','A_P1_LGB','A_P0_LGB_TUNED_TRANSFER'),('algorithm_and_own_tuning','A_P1_CAT','A_P1_LGB'),('contemporaneous_process_LGB','B_P1_LGB','A_P1_LGB'),('contemporaneous_process_CAT','B_P1_CAT','A_P1_CAT'),('remove_year','A_P1_NO_YEAR','A_P1_LGB'),('remove_coordinates','A_P1_NO_GEO','A_P1_LGB'),('total_optimization_A_LGB','A_P1_LGB','P0_M3'),('total_optimization_A_CAT','A_P1_CAT','P0_M3'),('explicit_deficit_radiation_and_disjoint_soil_control','A_P1_DEFICIT_RAD_CONTROL','A_P1_LGB')];boot=[]
 for (end,mode),p in pred.groupby(['endpoint','validation']):
  blocks=sorted(p.block_200km.unique());rng=np.random.default_rng(SEED);draw=rng.integers(0,len(blocks),(1000,len(blocks)));bd=OUT/'performance_bootstrap';bd.mkdir(exist_ok=True);np.savez_compressed(bd/f'{end}_{mode}_block_draws.npz',block_ids=np.asarray(blocks),draws=draw,seed=SEED)
  for name,new,old in comparisons+[('total_A_LGB_vs_best_frozen_family','A_P1_LGB','P0_BEST'),('total_A_CAT_vs_best_frozen_family','A_P1_CAT','P0_BEST')]:
   if old=='P0_BEST':old='P0_M1' if mode=='spatial' and end in ['E2','E3'] else 'P0_M2' if mode=='temporal_reused' and end=='E2' else 'P0_M3'
   a=p[p.model.eq(new)].set_index('event_id');b=p[p.model.eq(old)].set_index('event_id');b=b.loc[a.index];assert np.array_equal(a.observed,b.observed);z=pd.DataFrame(dict(block=a.block_200km,y=a.observed,yy=a.observed**2,new_error=a.residual**2,old_error=b.residual**2));s=z.groupby('block').agg(n=('y','size'),y=('y','sum'),yy=('yy','sum'),new_error=('new_error','sum'),old_error=('old_error','sum')).reindex(blocks).to_numpy();r=s[draw].sum(axis=1);sst=r[:,2]-r[:,1]**2/r[:,0];delta=(r[:,4]-r[:,3])/sst;np.save(bd/f'{end}_{mode}_{name}_delta_R2.npy',delta);point=metrics(a.observed,a.predicted)['R2']-metrics(b.observed,b.predicted)['R2'];boot.append(dict(endpoint=end,validation=mode,contrast=name,new_model=new,reference_model=old,delta_R2=point,CI_low=np.quantile(delta,.025),CI_high=np.quantile(delta,.975),n_events=len(a),n_blocks=len(blocks),bootstrap_replicates=1000,interpretation='paired full 200km block resampling of fixed heldout predictions; conditional on fitted pipelines; nominal contrast CI; no simultaneous-family claim'))
 save(boot,'V411_PAIRED_INCREMENTAL_BLOCK_CI.csv')
 subgroup=[];flags={}
 for end in ['E1','E3']:
  a=read(V48/f'V48_{end}_EVENT_LEVEL.parquet',columns=['event_id','source','phase','value','n_pre','n_post']);a=a[a.phase.eq('POST4_10')&a.value.notna()&a.source.isin(['TERRA','AQUA'])];flags[end]={s:set(a.loc[a.source.eq(s),'event_id']) for s in ['TERRA','AQUA']};flags[end]['MIN3']=set(a.loc[a.n_pre.ge(3)&a.n_post.ge(3),'event_id'])
 a=read(V410/'V410_C0_COMMON_OBSERVATION_SUPPORT.parquet');flags['E2']={s:set(a.loc[a.source.eq(s)&a.frozen_E2_satellite_value.notna(),'event_id']) for s in ['TERRA','AQUA']};flags['E2']['MIN3']=set(d.loc[d.audit_E2_MIN3,'event_id']);dlookup=d.set_index('event_id')
 for (end,track,mode,model),p in pred.groupby(['endpoint','track','validation','model']):
  cov=dlookup.loc[p.event_id];dev=d[d['target_'+end].notna()&d.event_year.le(2020)];definitions=[]
  for label in ['TERRA','AQUA','MIN3']:definitions.append((label,p.event_id.isin(flags[end][label]).to_numpy()))
  for c,short in [('pre_RootSM_32','RootSM'),('pre_vpd_hourly_mean_kPa_32','VPD')]:
   cut=dev[c].median();definitions.extend([(short+'_LOW',cov[c].le(cut).to_numpy()),(short+'_HIGH',cov[c].gt(cut).to_numpy())])
  for lc in sorted(cov.lc_prior_igbp_mode.dropna().unique()):definitions.append(('LC_'+str(int(lc)),cov.lc_prior_igbp_mode.eq(lc).to_numpy()))
  definitions.append(('LC_MISSING',cov.lc_prior_igbp_mode.isna().to_numpy()))
  for group,mask in definitions:
   z=p[mask]
   if len(z)>1:subgroup.append(dict(endpoint=end,track=track,validation=mode,model=model,subgroup=group,n_sites=z.site_id.nunique(),**metrics(z.observed,z.predicted)))
 save(subgroup,'V411_SUBGROUP_PERFORMANCE.csv');geo=read(V49/'V49_FIXED_GEOGRAPHIC_BLOCK_MEMBERSHIP.csv').set_index('site_id');moran=[]
 for (end,mode,model),p in pred[pred.model.isin(['A_P1_LGB','A_P1_CAT','B_P1_LGB','B_P1_CAT'])].groupby(['endpoint','validation','model']):
  s=p.groupby('site_id').residual.mean();coord=geo.loc[s.index,['laea_easting_m','laea_northing_m']].to_numpy();neigh=cKDTree(coord).query(coord,k=9)[1][:,1:];x=s.to_numpy()-s.mean();den=x@x;I=float(np.sum(x[:,None]*x[neigh])/(8*den));rng=np.random.default_rng(SEED+11);null=[]
  for rep in range(199):
   z=rng.permutation(x);null.append(np.sum(z[:,None]*z[neigh])/(8*den))
  moran.append(dict(endpoint=end,validation=mode,model=model,n_sites=len(s),residual_Moran_I=I,permutation_p=(1+np.sum(np.abs(null)>=abs(I)))/200,neighbors=8,permutations=199,definition='directed 8-nearest native-site mean heldout residuals in frozen LAEA; no spatial interpolation'))
 save(moran,'V411_RESIDUAL_SPATIAL_CORRELATION.csv');ledger('V411_COLLECT_INPUT_SHA256.csv');js(dict(status='COMPLETE',fitted_models=len(folds),prediction_rows=len(pred),comparison_rows=len(result),tuning_inner_evaluations=len(hist)),OUT/'V411_COLLECTION_COMPLETE.json');print('COLLECTION_COMPLETE',len(folds),len(pred),flush=True)
if __name__=='__main__':run()
