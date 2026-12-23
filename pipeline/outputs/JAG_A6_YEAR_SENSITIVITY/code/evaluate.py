"""Paired event-level and frozen 200 km cluster-bootstrap analyses."""
from fit import *
sys.path.insert(0,str(A6/'code'))
from core_a6 import metrics
MODELS=['original_A','original_B','no_year_A','no_year_B']
DIFF=['original_B_minus_A','no_year_B_minus_A','A_no_year_minus_original','B_no_year_minus_original','change_in_B_minus_A']
MET=['R2','RMSE','MAE','Pearson_r','prediction_bias','calibration_intercept','calibration_slope','MSE']
def paired(d):
    a,b,c,f=[d[k] for k in MODELS]
    return dict(zip(DIFF,[b-a,f-c,c-a,f-b,(f-c)-(b-a)]))
def collect():
    audit=pd.read_csv(OUT/'A6_YEAR_FEATURE_AND_SPLIT_AUDIT.csv',dtype={'fold':str})
    assert len(audit)==36 and not audit.duplicated(['endpoint','scope','fold','track']).any()
    rows=[]
    for e in END:
        for s,k in SCOPES:
            fields=META+['observed']
            parts=[]
            for t in 'AB':
                d=OUT/f'models/{e}_{s}_{k}_{t}'
                done=js(d/'complete.json')
                assert sha(d/'model.txt')==done['sha256']
                p=pd.read_parquet(d/'predictions.parquet')
                assert digest(p.event_id)==done['audit']['test_id_sha256'] and digest(p.observed)==done['audit']['target_sha256']
                parts.append(p)
            pd.testing.assert_frame_equal(parts[0][fields],parts[1][fields],check_exact=True)
            rows.append(parts[0].join(parts[1][['original_B','no_year_B']]).assign(endpoint=e,validation=s,fold=k))
    pred=pd.concat(rows,ignore_index=True)
    keys=['endpoint','validation','event_id']
    a=pd.read_parquet(A6/'A6_EVENT_PREDICTION_DIAGNOSTICS.parquet').rename(columns={'A':'original_A','B':'original_B'})
    assert not pred.duplicated(keys).any() and not a.duplicated(keys).any() and len(a)==len(pred)
    aligned=pred.set_index(keys).loc[a.set_index(keys).index].reset_index()
    for c in aligned.columns.drop(['no_year_A','no_year_B']):
        assert np.array_equal(aligned[c],a[c]),c
    assert np.max(abs(a.observed-a.value_C))<1e-10 and np.max(abs(a.observed-(a.POST-a.PRE)))<1e-10
    components=pd.read_parquet(A6/'A6_EVENT_THERMAL_COMPONENTS.parquet')
    mat=components.set_index(['endpoint','event_id'])
    pd.testing.assert_frame_equal(mat.loc[a.set_index(['endpoint','event_id']).index],a.set_index(['endpoint','event_id'])[mat.columns],check_exact=True,check_dtype=False)
    a['no_year_A']=aligned.no_year_A
    a['no_year_B']=aligned.no_year_B
    assert np.isfinite(a[MODELS+['observed']].values).all()
    a.to_parquet(OUT/'A6_YEAR_PREDICTIONS.parquet',index=False,compression='zstd')
    return a
def boot(q,blocks,ix):
    # All four predictions enter a single matrix of block sufficient statistics.
    y=q.observed.to_numpy(float)
    d={'n':np.ones(len(q)),'y':y,'yy':y*y}
    for m in MODELS:
        p=q[m].to_numpy(float)
        d.update({m+'p':p,m+'pp':p*p,m+'yp':p*y,m+'ss':(p-y)**2,m+'ae':abs(p-y)})
    z=pd.DataFrame(d).groupby(q[B].to_numpy()).sum().reindex(blocks,fill_value=0).to_numpy()
    totals=np.vstack((z.sum(axis=0),z[ix].sum(axis=1)))
    S=dict(zip(d,totals.T))
    n=S['n']
    assert np.all(n>1)
    ym=S['y']/n
    vy=S['yy']/n-ym**2
    results={}
    for m in MODELS:
        pm=S[m+'p']/n
        vp=S[m+'pp']/n-pm**2
        cov=S[m+'yp']/n-ym*pm
        mse=S[m+'ss']/n
        slope=cov/vp
        results[m]=np.column_stack((1-mse/vy,np.sqrt(mse),S[m+'ae']/n,cov/np.sqrt(vp*vy),pm-ym,ym-slope*pm,slope,mse))
        val=metrics(y,q[m])
        np.testing.assert_allclose(results[m][0],[val[k] for k in MET],atol=1e-10,rtol=0)
    results.update(paired(results))
    assert all(np.isfinite(r).all() for r in results.values())
    np.testing.assert_allclose(results[DIFF[4]],results[DIFF[3]]-results[DIFF[2]],atol=1e-12,rtol=0)
    return results
def main():
    a=collect()
    frozen=pd.read_csv(A6/'A6_MODEL_BASELINE_REPRODUCTION.csv').set_index(['endpoint','scope','model'])
    draws=pd.read_parquet(A6/'A6_PAIRED_TRACK_BOOTSTRAP_DRAWS.parquet')
    ci=pd.read_csv(A6/'A6_PAIRED_TRACK_INCREMENTS.csv').set_index(['endpoint','scope','measure'])
    pooled,annual,details,replicates=[],[],[],[]
    for e in END:
        for s in [TEMP,'spatial']:
            src=V/f'performance_bootstrap/{e}_{s}_block_draws.npz'
            with np.load(src,allow_pickle=True) as archive:
                blocks,ix,seed=archive['block_ids'],archive['draws'],int(archive['seed'])
            q=a[(a.endpoint==e)&(a.validation==s)]
            assert sorted(q[B].unique())==list(blocks) and ix.shape==(1000,len(blocks))
            assert np.array_equal(ix,np.random.default_rng(seed).integers(0,len(blocks),size=ix.shape))
            if s=='spatial':
                assert q.groupby(B).fold.nunique().eq(1).all() and q.fold.nunique()==5
            for yr in (['pooled',2021,2022,2023,2024] if s==TEMP else ['pooled']):
                u=q if yr=='pooled' else q[q.event_year==yr]
                info=dict(endpoint=e,scope=s,period=str(yr),n_events=len(u),n_sites=u.site_id.nunique(),n_blocks=u[B].nunique())
                results=boot(u,blocks,ix)
                for label,arr in results.items():
                    row=dict(**info,comparison=label,**dict(zip(MET,arr[0])))
                    (pooled if yr=='pooled' else annual).append(row)
                    if yr=='pooled' and label in MODELS[:2]:
                        old=frozen.loc[(e,s,label[-1]+'_P1_LGB'),MET]
                        np.testing.assert_allclose(arr[0],old.to_numpy(float),atol=1e-10,rtol=0)
                    lo,hi=np.quantile(arr[1:],[.025,.975],axis=0)
                    for j,m in enumerate(MET):
                        details.append(dict(**info,comparison=label,metric=m,estimate=arr[0,j],ci_low=lo[j],ci_high=hi[j],
                            replicates=len(ix),seed=seed,n_draw_blocks=len(blocks),method='paired 200 km blocks, pointwise percentile 95%'))
                        if yr=='pooled' and label==DIFF[0] and m in ('R2','MSE','RMSE','MAE'):
                            key='delta_'+m+'_B_minus_A'
                            ref=draws[(draws.endpoint==e)&(draws.scope==s)].sort_values('draw')
                            np.testing.assert_allclose(ref[key],arr[1:,j],atol=1e-10,rtol=0)
                            np.testing.assert_allclose(ci.loc[(e,s,key),['estimate','ci_low','ci_high']].to_numpy(float),[arr[0,j],lo[j],hi[j]],atol=1e-10,rtol=0)
                    replicates.append(pd.DataFrame(arr[1:],columns=MET).assign(endpoint=e,scope=s,period=str(yr),comparison=label,draw=np.arange(1000)))
    assert len(pooled)==54 and len(annual)==108 and len(details)==1296
    csv('PERFORMANCE_SUMMARY',pooled)
    csv('ANNUAL_PERFORMANCE',annual)
    csv('PAIRED_BOOTSTRAP',details)
    pd.concat(replicates,ignore_index=True).to_parquet(OUT/'A6_YEAR_BOOTSTRAP_DRAWS.parquet',index=False,compression='zstd')
    log(f'{len(a)} matched event records, {len(details)} estimates with paired CIs, archived draws reproduced')
if __name__=='__main__':main()

