# -*- coding: utf-8 -*-
from common_v48 import *
def combine(d,column='value'):
 d=d[d[column].notna()];keys=['event_id','site_id','year','pilot_group','endpoint','phase'];a=d.groupby(keys)[column].mean().rename('value').reset_index();a['n_sensors']=d.groupby(keys).source.nunique().to_numpy();return a
def boot(a,block='site_id'):
 q=a[a.value.notna()].drop_duplicates('event_id');group=q.groupby(block).value.agg(['sum','count']);nb=len(group)
 if not len(q):return dict(estimate=np.nan,ci_low=np.nan,ci_high=np.nan,n_events=0,n_sites=0,n_blocks=0,B=B)
 point=float(q.value.mean());direction=np.sign(point);sm=q.groupby('site_id').value.mean();out=dict(estimate=point,n_events=len(q),n_sites=q.site_id.nunique(),n_blocks=nb,B=B,event_fraction_negative=float(q.value.lt(0).mean()),event_fraction_positive=float(q.value.gt(0).mean()),event_fraction_same_direction=float((np.sign(q.value)==direction).mean()),grid_mean_fraction_negative=float(sm.lt(0).mean()),grid_mean_fraction_positive=float(sm.gt(0).mean()),grid_fraction_same_direction=float((np.sign(sm)==direction).mean()))
 if nb<5:out.update(ci_low=np.nan,ci_high=np.nan,status='FEWER_THAN5_BLOCKS');return out
 rng=np.random.default_rng(SEED);idx=rng.integers(0,nb,(B,nb));draw=group['sum'].to_numpy()[idx].sum(axis=1)/group['count'].to_numpy()[idx].sum(axis=1);ci=np.quantile(draw,[.025,.975]);out.update(ci_low=float(ci[0]),ci_high=float(ci[1]),bootstrap_se=float(draw.std(ddof=1)),status='ESTIMATED_NOMINAL_PERCENTILE');return out
def run():
 cols=['event_id','site_id','year','pilot_group','source','phase','variant','endpoint','value','n_pre','n_post','warm_change_0','warm_change_05'];d=read(OUT/'V48_ALL_SATELLITE_EFFECTS.parquet',columns=cols);main=d[d.variant.eq('MAIN_PHYSICAL_DAY')].copy();ev=combine(main);parquet(ev,OUT/'V48_MAIN_EVENT_EQUAL_EFFECTS.parquet');est=[];ci=[]
 for (end,phase),q in ev.groupby(['endpoint','phase']):
  r=dict(endpoint=end,phase=phase,unit='degC',estimand='EVENT_EQUAL_WITHIN_EVENT_SENSOR_EQUAL',**boot(q));est.append(r);ci.append(dict(**r,interval='NOMINAL_95',bootstrap_level='site_id'))
 # Two-endpoint family, common complete site-cluster resampling draws.
 early=ev[ev.phase.eq('POST4_10')];w=early.pivot(index=['event_id','site_id'],columns='endpoint',values='value').reindex(columns=['E1','E3']);s=w.groupby(level='site_id').sum();n=w.notna().groupby(level='site_id').sum();point=s.sum().to_numpy()/n.sum().to_numpy();rng=np.random.default_rng(SEED);ix=rng.integers(0,len(s),(B,len(s)));den=n.to_numpy()[ix].sum(axis=1);draw=s.to_numpy()[ix].sum(axis=1)/den;se=draw.std(axis=0,ddof=1);valid=np.isfinite(draw).all(axis=1);maxT=np.max(abs((draw[valid]-point)/se),axis=1);critical=float(np.quantile(maxT,.95));np.savez_compressed(OUT/'V48_PRIMARY_COMMON_BOOTSTRAP_DRAWS.npz',site_id=s.index.to_numpy(dtype='U32'),site_indices=ix.astype(np.uint16),E1_E3_estimates=draw,observed=point,bootstrap_se=se,max_standardized_error=maxT,critical=critical)
 for i,end in enumerate(['E1','E3']):
  q=early[early.endpoint.eq(end)];r=boot(q);assert abs(r['estimate']-point[i])<1e-10
  # Nominal primary intervals also use the exact same two-endpoint family draws.
  lo,hi=np.quantile(draw[:,i],[.025,.975]);r.update(ci_low=float(lo),ci_high=float(hi),bootstrap_se=float(se[i]))
  for z in est:
   if z['endpoint']==end and z['phase']=='POST4_10':z.update(r)
  ci=[z for z in ci if not(z['endpoint']==end and z['phase']=='POST4_10')];ci.append(dict(endpoint=end,phase='POST4_10',unit='degC',interval='NOMINAL_95_SHARED_FAMILY_DRAWS',bootstrap_level='site_id',**r));ci.append(dict(endpoint=end,phase='POST4_10',unit='degC',interval='SIMULTANEOUS_95_E1_E3_MAX_STANDARDIZED_ERROR',bootstrap_level='site_id',estimate=float(point[i]),ci_low=float(point[i]-critical*se[i]),ci_high=float(point[i]+critical*se[i]),bootstrap_se=float(se[i]),critical_maxT=critical,n_events=len(q),n_sites=q.site_id.nunique(),n_blocks=len(s),B=B,complete_draws=int(valid.sum())))
 save(est,'V48_MAIN_EFFECT_ESTIMATES.csv');save(ci,'V48_BOOTSTRAP_CI.csv')
 temporal=[]
 for label,part in [('2001_2020',ev[ev.year.le(2020)]),('2021_2024',ev[ev.year.ge(2021)])]+[(str(y),ev[ev.year.eq(y)]) for y in range(2001,2025)]:
  for (end,phase),q in part.groupby(['endpoint','phase']):temporal.append(dict(period=label,endpoint=end,phase=phase,prediction_validation=False,**boot(q)))
 save(temporal,'V48_TEMPORAL_STAGE_RESULTS.csv');sat=[]
 for (src,end,phase),q in main.groupby(['source','endpoint','phase']):sat.append(dict(source=src,endpoint=end,phase=phase,**boot(q)))
 save(sat,'V48_SATELLITE_STRATIFIED_RESULTS.csv')
 sens=[];sens_event=[]
 def add(label,part,column='value',unit='degC'):
  a=combine(part,column);a['sensitivity']=label;sens_event.append(a)
  for (end,phase),q in a.groupby(['endpoint','phase']):sens.append(dict(sensitivity=label,endpoint=end,phase=phase,unit=unit,**boot(q)))
 add('BEFORE_NEXT_FROZEN_ONSET',d[d.variant.eq('BEFORE_NEXT_FROZEN_ONSET')]);add('THERMAL_CYCLE_BOTH_MEMBERS_IN_PHASE',d[d.variant.eq('THERMAL_CYCLE_SENSITIVITY')]);add('MIN3_REAL_DAYS_IN_EACH_STAGE',main[main.n_pre.ge(3)&main.n_post.ge(3)])
 earlysat=main[main.phase.eq('POST4_10')];common=earlysat.pivot(index=['event_id','source'],columns='endpoint',values='value').dropna().reset_index()[['event_id','source']];add('E1_E3_COMMON_EARLY_EVENT_SATELLITE_SET',main.merge(common,on=['event_id','source'],how='inner'))
 good=main[main.value.notna()].groupby(['event_id','source','endpoint']).phase.nunique();both=good[good.eq(3)].reset_index()[['event_id','source','endpoint']];add('FOUR_PHASE_COMMON_EVENT_SATELLITE_SET',main.merge(both,on=['event_id','source','endpoint'],how='inner'))
 ns=main[main.value.notna()].groupby(['event_id','endpoint','phase']).source.nunique();both=ns[ns.eq(2)].reset_index()[['event_id','endpoint','phase']];add('BOTH_SATELLITES_REQUIRED',main.merge(both,on=['event_id','endpoint','phase'],how='inner'))
 for label,mask in [('ORIGINAL_DEVELOPMENT24',main.pilot_group.isin(['EXISTING12','DEV12'])),('PRIOR_EXPANSION60',main.pilot_group.eq('EXPANSION60')),('NEW_FULL_BASIN_GRIDS',main.pilot_group.eq('NEW_FULL_BASIN')),('HISTORICAL2001_2020',main.year.le(2020)),('TEMPORAL2021_2024_NOT_PREDICTIVE_VALIDATION',main.year.ge(2021))]:add(label,main[mask])
 for col,label in [('warm_change_0','POSITIVE_ANOMALY_THRESHOLD_0C'),('warm_change_05','POSITIVE_ANOMALY_THRESHOLD_PLUS05C')]:add(label,main,col,'probability_change_E1_or_paired_asymmetry_change_E3')
 save(sens,'V48_SENSITIVITY_RESULTS.csv');parquet(pd.concat(sens_event,ignore_index=True),OUT/'V48_SENSITIVITY_EVENT_EFFECTS.parquet')
 # Frozen weather cluster IDs exist only for the earlier pilot event catalog.
 fp=ROOT/'outputs/V38_EVENT_REFERENCE_AND_SPATIAL_ANALYSIS_ONLY/EXPANSION_INGEST_AND_SIGNALS/V38_EXPANDED_FROZEN_EVENT_REGISTRY.csv';wx=read(fp,usecols=['event_id','expanded_weather_cluster_200']).drop_duplicates('event_id');weather=[]
 for (end,phase),q in ev.groupby(['endpoint','phase']):
  a=q.merge(wx,on='event_id',how='left',validate='one_to_one');matched=a[a.expanded_weather_cluster_200.notna()];weather.append(dict(endpoint=end,phase=phase,full_basin_status='NOT_COMPLETED_FROZEN_FULL_BASIN_WEATHER_IDS_UNAVAILABLE',all_events=len(a),matched_frozen_events=len(matched),matched_fraction=len(matched)/len(a),radius_km=200,new_clusters_constructed=False,partial_context_estimate=matched.value.mean()))
  if len(matched):weather.append(dict(endpoint=end,phase=phase,full_basin_status='PARTIAL_OLD_COHORT_ONLY_NOT_FULL_BASIN_SENSITIVITY',**boot(matched,block='expanded_weather_cluster_200')))
 save(weather,'V48_FROZEN_200KM_WEATHER_CLUSTER_COVERAGE.csv');ledger('V48_STATISTICS_INPUT_SHA256.csv');js(dict(status='COMPLETE',B=B,seed=SEED,primary_family=['E1_POST4_10','E3_POST4_10'],common_site_draws=True,critical_max_standardized_error=critical,finite_primary_draws=int(valid.sum()),whole_site_resampling='Site sums/counts are exact sufficient statistics of copied entire event/source/reference clusters; no within-site resampling',weather_full_basin='NOT_COMPLETED_NO_FROZEN_IDS',effect_selection_by_significance=False),OUT/'V48_STATISTICS_COMPLETE.json');print(pd.DataFrame(est).to_string(index=False),flush=True)
if __name__=='__main__':run()
