"""Independent read-back of saved trees, event rosters, resamples and input fingerprints."""
from fit import *
from evaluate import MODELS,DIFF,MET
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
def calc(z):
    y=z.observed.to_numpy()
    stats=[]
    for field in MODELS:
        p=z[field].to_numpy()
        beta,alpha=np.polyfit(p,y,1)
        mse=mean_squared_error(y,p)
        stats.append([r2_score(y,p),np.sqrt(mse),mean_absolute_error(y,p),np.corrcoef(p,y)[0,1],np.mean(p-y),alpha,beta,mse])
    a,b,c,d=np.array(stats)
    return np.vstack([a,b,c,d,b-a,d-c,c-a,d-b,(d-b)-(c-a)])
def main():
    initial=js(OUT/'input_sha256.json')
    assert snapshot()==initial
    audit=pd.read_csv(OUT/'A6_YEAR_FEATURE_AND_SPLIT_AUDIT.csv',dtype={'fold':str})
    pred=pd.read_parquet(OUT/'A6_YEAR_PREDICTIONS.parquet')
    f=pd.read_parquet(V/'V411_EVENT_PHYSICAL_FEATURES.parquet').set_index('event_id')
    proc=pd.read_parquet(V/'V411_TRACK_B_PROCESS_FEATURES.parquet').set_index(['endpoint','event_id'])
    sections=pd.read_csv(OUT/'separation/A6_TRAIN_TEST_LEAKAGE_AUDIT.csv',dtype={'fold':str})
    assert pd.read_csv(OUT/'separation/A6_ACCEPTANCE_QC.csv').status.eq('PASS').all()
    checks=[]
    for r in audit.itertuples():
        e,s,k,t=r.endpoint,r.scope,r.fold,r.track
        dest=OUT/f'models/{e}_{s}_{k}_{t}'
        spec=js(dest/'spec.json')
        cur=pred[(pred.endpoint==e)&(pred.validation==s)&(pred.fold==k)]
        split=pd.read_parquet(ROOT/r.source/'split_ids.parquet')
        train=split.loc[split.role.eq('train'),'event_id']
        ids=split.loc[split.role.eq('test'),'event_id']
        assert digest(train)==r.train_id_sha256 and digest(ids)==r.test_id_sha256
        assert digest(f.loc[train,'target_'+e])==r.train_target_sha256
        assert digest(f.loc[ids,'target_'+e])==r.target_sha256 and set(ids)==set(cur.event_id)
        q=f.loc[cur.event_id]
        if t=='B':q=q.join(proc.loc[e],how='left',validate='one_to_one')
        assert np.array_equal(cur.observed,q['target_'+e])
        assert 'event_year' not in spec['features'] and len(spec['features'])==r.no_year_features
        z=q[spec['features']].to_numpy(float)
        z=np.where(np.isfinite(z),z,spec['median'])
        tree=lgb.Booster(model_str=(dest/'model.txt').read_text('utf8'))
        p=tree.predict(z,num_threads=3)
        assert np.array_equal(p,cur['no_year_'+t]) and tree.num_trees()==r.original_iterations
        rec=sections[(sections.endpoint==e)&(sections.scope==s)&(sections.fold==k)&(sections.status=='PASS')].iloc[0]
        assert rec.n_train==len(train) and rec.n_test==len(ids)
        checks.append(dict(endpoint=e,scope=s,fold=k,track=t,tree_replay_error=max(abs(p-cur['no_year_'+t])),
                           events_in_both=int(rec.events_in_both),sites_in_both=int(rec.sites_in_both),blocks_in_both=int(rec.blocks_in_both),
                           shared_exact_keys=int(rec.exact_shared_keys),training_after_cutoff=int(rec.training_events_at_or_after_cutoff) if s==TEMP else None))
    assert len(checks)==36
    csv('REPLAY_CHECKS',checks)
    boot=pd.read_parquet(OUT/'A6_YEAR_BOOTSTRAP_DRAWS.parquet')
    summary=pd.concat([pd.read_csv(OUT/f'A6_YEAR_{x}.csv',dtype={'period':str}) for x in ['PERFORMANCE_SUMMARY','ANNUAL_PERFORMANCE']])
    ci=pd.read_csv(OUT/'A6_YEAR_PAIRED_BOOTSTRAP.csv',dtype={'period':str})
    order=MODELS+DIFF
    errors=[]
    for (e,s,yr),scores in summary.groupby(['endpoint','scope','period']):
        panel=pred[(pred.endpoint==e)&(pred.validation==s)].reset_index(drop=True)
        with np.load(V/f'performance_bootstrap/{e}_{s}_block_draws.npz',allow_pickle=True) as data:
            groups,idx=data['block_ids'],data['draws']
        mask=np.ones(len(panel),bool) if yr=='pooled' else panel.event_year.eq(int(yr))
        rows=[np.flatnonzero(mask & panel[B].eq(block)) for block in groups]
        rep=boot[(boot.endpoint==e)&(boot.scope==s)&(boot.period==yr)]
        mat=rep.set_index(['draw','comparison']).loc[pd.MultiIndex.from_product([range(1000),order]),MET].to_numpy().reshape(1000,9,len(MET))
        target=ci[(ci.endpoint==e)&(ci.scope==s)&(ci.period==yr)].set_index(['comparison','metric']).loc[pd.MultiIndex.from_product([order,MET])]
        point=scores.set_index('comparison').loc[order,MET].values
        for val,key in [(point,'estimate'),(np.percentile(mat,2.5,axis=0),'ci_low'),(np.percentile(mat,97.5,axis=0),'ci_high')]:
            np.testing.assert_allclose(val.ravel(),target[key],rtol=0,atol=1e-12)
        errors.append(np.max(abs(calc(panel[mask])-point)))
        for draw in (0,499,999):
            expanded=panel.iloc[np.concatenate([rows[i] for i in idx[draw]])]
            errors.append(np.max(abs(calc(expanded)-mat[draw])))
    assert max(errors)<1e-10 and len(errors)==72
    last=snapshot()
    assert last==initial
    csv('INPUT_INTEGRITY',[dict(path=k,before=v,after=last[k],match=v==last[k]) for k,v in initial.items()])
    save_json(OUT/'verified.json',dict(max_score_error=max(errors),total_hashes=len(last),a6_files=sum(1 for p in A6.rglob('*') if p.is_file()),
            frozen_inputs=len(pd.read_csv(A6/'A6_INPUT_SHA256.csv')),original_max_error=audit.original_replay_max_abs_error.max(),
            separation_checks=len(pd.read_csv(OUT/'separation/A6_ACCEPTANCE_QC.csv')),n_predictions=len(pred)))
    log(f'Independent read-back passed. Max score difference {max(errors):.3g}')
if __name__=='__main__':main()

