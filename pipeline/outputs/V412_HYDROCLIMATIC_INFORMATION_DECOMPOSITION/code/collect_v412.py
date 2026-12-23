# coding: utf-8
from common_v412 import *
from models_v412 import metrics
CONTRASTS=[('TEMPERATURE','B1','B0'),('RADIATION','B2','B0'),('RADIATION_GIVEN_TEMPERATURE','B3','B1'),('TEMPERATURE_GIVEN_RADIATION','B3','B2'),('OTHER_GIVEN_TEMPERATURE_RADIATION','B4','B3')]
EXTRA=[('WATER_GIVEN_TR','BW','B3'),('ENERGY_GIVEN_TR','BE','B3'),('ADDITIONAL_TO_WATER','B4','BW'),('ADDITIONAL_TO_ENERGY','B4','BE')]
def scopes(p):
 return [('spatial',p[p.validation.eq('spatial')]),('temporal_reused',p[p.validation.eq('temporal_reused')])]+[(j,p[p.job.eq(j)]) for j in ['rolling_2014','rolling_2017']]
def block_stats(a,b,draw,blocks):
 b=b.set_index('event_id').loc[a.event_id];assert np.array_equal(a.observed.to_numpy(),b.observed.to_numpy());s=a.assign(yy=a.observed**2,newSSE=a.residual**2,oldSSE=b.residual.to_numpy()**2,newSAE=a.residual.abs(),oldSAE=b.residual.abs().to_numpy()).groupby('block_200km').agg(n=('observed','size'),y=('observed','sum'),yy=('yy','sum'),newSSE=('newSSE','sum'),oldSSE=('oldSSE','sum'),newSAE=('newSAE','sum'),oldSAE=('oldSAE','sum')).reindex(blocks).to_numpy();r=s[draw].sum(axis=1);sst=r[:,2]-r[:,1]**2/r[:,0];return dict(delta_R2=(r[:,4]-r[:,3])/sst,delta_MSE_C2=(r[:,4]-r[:,3])/r[:,0],delta_RMSE=np.sqrt(r[:,3]/r[:,0])-np.sqrt(r[:,4]/r[:,0]),delta_MAE=(r[:,5]-r[:,6])/r[:,0])
def run():
 frames=[];fold=[];replay=[]
 for p in sorted((OUT/'models').glob('*/*/*/evaluation.json')):
  e=json.loads(p.read_text(encoding='utf-8-sig'));fold.append(dict(target=e['target'],model=e['model'],job=e['job'],validation=e['validation'],n_sites=e['n_test_sites'],n_train=e['n_train'],iteration=e['iteration'],n_features=e['n_features'],**e['test_metrics']));frames.append(read(p.parent/'predictions.parquet'));audit=p.parent/'LEGACY_B4_REPLAY_AUDIT.json'
  if audit.exists():
   r=json.loads(audit.read_text(encoding='utf-8-sig'));replay.append(dict(target=r['target'],job=r['job'],input_columns_identical=r['input_columns_identical'],maximum_imputation_difference=r['maximum_imputation_difference'],legacy_prediction_replay_error=r['legacy_prediction_replay_error'],legacy_iteration=r['legacy_iteration'],new_fixed_iteration=r['new_fixed_iteration'],same_tree_count=r['same_tree_count'],new_vs_legacy_mean_absolute_prediction_difference=r['new_vs_legacy_mean_absolute_prediction_difference'],new_R2=r['new_metrics']['R2'],legacy_R2=r['legacy_metrics']['R2'],interpretation=r['interpretation']))
 pred=pd.concat(frames,ignore_index=True);parquet(pred,OUT/'V412_ALL_EVENT_PREDICTIONS.parquet');save(replay,'V412_B4_LEGACY_REPLICATION_AUDIT.csv');fold=pd.DataFrame(fold);overall=[];yearly=[]
 for (target,validation,model),q in pred.groupby(['target','validation','model']):
  assert q.event_id.is_unique;overall.append(dict(target=target,validation=validation,model=model,n_sites=q.site_id.nunique(),**metrics(q.observed,q.predicted)))
  for y,a in q.groupby('event_year'):yearly.append(dict(target=target,validation=validation,model=model,job='YEAR_'+str(y),summary_type='year',event_year=y,n_sites=a.site_id.nunique(),**metrics(a.observed,a.predicted)))
 perf=pd.DataFrame(overall);save(perf[perf.validation.eq('spatial')&perf.model.isin(['B0','B1','B2','B3','B4'])],'V412_B0_B4_SPATIAL_OOF.csv');save(perf[perf.validation.eq('temporal_reused')&perf.model.isin(['B0','B1','B2','B3','B4'])],'V412_B0_B4_TEMPORAL_REEVALUATION.csv');fold['summary_type']='space_fold_or_rolling_window';save(pd.concat([fold,pd.DataFrame(yearly)],ignore_index=True),'V412_YEAR_AND_SPATIAL_FOLD_RESULTS.csv');save(perf,'V412_ALL_MODEL_PERFORMANCE.csv');bootstrap=[];increments=[];cache={};draw_cache={};replicas=[];bdir=OUT/'bootstrap';bdir.mkdir(exist_ok=True)
 for target in TARGETS:
  for scope,q in scopes(pred[pred.target.eq(target)]):
   blocks=sorted(q.block_200km.unique());draw=np.random.default_rng(SEED).integers(0,len(blocks),(1000,len(blocks)));key=parent_target(target)+'_'+scope
   if key in draw_cache:assert blocks==draw_cache[key][0] and np.array_equal(draw,draw_cache[key][1])
   else:draw_cache[key]=(blocks,draw);np.savez_compressed(bdir/(key+'_draws.npz'),block_ids=np.asarray(blocks),draws=draw,seed=SEED)
   for label,new,old in CONTRASTS+(EXTRA if target in ['E1','E3','E2'] else []):
    a=q[q.model.eq(new)].sort_values('event_id');b=q[q.model.eq(old)].set_index('event_id').loc[a.event_id].reset_index();assert a.event_id.tolist()==b.event_id.tolist();delta=block_stats(a,b,draw,blocks);ma=metrics(a.observed,a.predicted);mb=metrics(b.observed,b.predicted);point=dict(target=target,scope=scope,contrast=label,new_model=new,reference_model=old,delta_R2=ma['R2']-mb['R2'],delta_MSE_C2=float(np.mean(b.residual.to_numpy()**2-a.residual.to_numpy()**2)),delta_RMSE=ma['RMSE']-mb['RMSE'],delta_MAE=ma['MAE']-mb['MAE'],n_events=len(a),n_sites=a.site_id.nunique(),n_blocks=len(blocks),target_variance=ma['target_variance'],inference='conditional model information, not independent physical cause');increments.append(point);row=dict(**point,replicates=1000,seed=SEED,interval='nominal pointwise paired 200km full-block resampling of fixed heldout predictions',time_interpretation='historical year-conditional geographic composition; NOT independent-year migration uncertainty' if scope!='spatial' else 'geographic composition conditional on fitted blocked models')
    for stat,arr in delta.items():row[stat+'_CI_low']=np.quantile(arr,.025);row[stat+'_CI_high']=np.quantile(arr,.975)
    bootstrap.append(row);cache[(target,scope,label)]=delta;parquet(pd.DataFrame(dict(replicate=np.arange(1000),**delta)),bdir/f'{target}_{scope}_{label}.parquet')
 save(increments,'V412_CONDITIONAL_INFORMATION_INCREMENT.csv');save(bootstrap,'V412_SPATIAL_BLOCK_BOOTSTRAP.csv');boot=pd.DataFrame(bootstrap);extra=boot[boot.contrast.isin([x[0] for x in EXTRA])];save(extra,'V412_WATER_ENERGY_ADDITIONAL_ABLATION.csv')
 dn=[]
 for scope in ['spatial','temporal_reused','rolling_2014','rolling_2017']:
  for label,_,_ in CONTRASTS:
   day=cache[('DAY_COMPONENT',scope,label)];night=cache[('NIGHT_COMPONENT',scope,label)];a=boot[boot.target.eq('DAY_COMPONENT')&boot.scope.eq(scope)&boot.contrast.eq(label)].iloc[0];b=boot[boot.target.eq('NIGHT_COMPONENT')&boot.scope.eq(scope)&boot.contrast.eq(label)].iloc[0];row=dict(scope=scope,contrast=label,DAY_delta_R2=a.delta_R2,NIGHT_delta_R2=b.delta_R2,night_minus_day_delta_R2=b.delta_R2-a.delta_R2,DAY_target_variance=a.target_variance,NIGHT_target_variance=b.target_variance,DAY_delta_MSE_C2=a.delta_MSE_C2,NIGHT_delta_MSE_C2=b.delta_MSE_C2,night_minus_day_delta_MSE_C2=b.delta_MSE_C2-a.delta_MSE_C2,n_events=a.n_events,interpretation='same paired events/dates/capacity; different target variances; predictive contrast, not mechanism significance')
   for stat in ['delta_R2','delta_MSE_C2']:
    diff=night[stat]-day[stat];row['night_minus_day_'+stat+'_CI_low']=np.quantile(diff,.025);row['night_minus_day_'+stat+'_CI_high']=np.quantile(diff,.975)
   dn.append(row)
 save(dn,'V412_DAY_NIGHT_INFORMATION_CONTRAST.csv');component=perf[perf.target.isin(['DAY_COMPONENT','NIGHT_COMPONENT','E3'])].copy();indirect=[];indmetric=[];frozen=read(OUT/'V412_DAY_NIGHT_COMPONENT_EVENT_DATA.parquet').set_index('event_id').E3_FROZEN
 for (job,model),a in pred[pred.target.eq('DAY_COMPONENT')].groupby(['job','model']):
  b=pred[pred.target.eq('NIGHT_COMPONENT')&pred.job.eq(job)&pred.model.eq(model)].set_index('event_id').loc[a.event_id];z=a.copy();z['predicted']=b.predicted.to_numpy()-a.predicted.to_numpy();z['observed']=z.event_id.map(frozen);z['residual']=z.observed-z.predicted;z['target']='E3_INDIRECT';indirect.append(z)
 ind=pd.concat(indirect,ignore_index=True);parquet(ind,OUT/'V412_INDIRECT_E3_EVENT_PREDICTIONS.parquet');ic=[]
 for scope,q in scopes(ind):
  blocks=sorted(q.block_200km.unique());draw=draw_cache['E3_'+scope][1]
  for model,a in q.groupby('model'):
   direct=pred[pred.target.eq('E3')&pred.model.eq(model)];direct=dict(scopes(direct))[scope];b=direct.set_index('event_id').loc[a.event_id].reset_index();delta=block_stats(a,b,draw,blocks);r=dict(scope=scope,model=model,indirect_R2=metrics(a.observed,a.predicted)['R2'],direct_R2=metrics(b.observed,b.predicted)['R2'],delta_R2=metrics(a.observed,a.predicted)['R2']-metrics(b.observed,b.predicted)['R2'],delta_R2_CI_low=np.quantile(delta['delta_R2'],.025),delta_R2_CI_high=np.quantile(delta['delta_R2'],.975),n_events=len(a));ic.append(r)
 for (validation,model),q in ind.groupby(['validation','model']):indmetric.append(dict(target='E3_INDIRECT',validation=validation,model=model,n_sites=q.site_id.nunique(),**metrics(q.observed,q.predicted)))
 save(ic,'V412_DIRECT_VS_INDIRECT_E3.csv');save(pd.concat([component,pd.DataFrame(indmetric)],ignore_index=True),'V412_DAY_NIGHT_COMPONENT_MODELS.csv');ledger('V412_COLLECTION_INPUT_SHA256.csv');js(dict(status='COMPLETE',model_records=len(fold),event_prediction_rows=len(pred),bootstrap_contrasts=len(boot)),OUT/'V412_COLLECTION_COMPLETE.json');print('COLLECTION_COMPLETE',len(fold),len(pred),flush=True)
if __name__=='__main__':run()

