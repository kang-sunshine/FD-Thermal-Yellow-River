"""Run from this directory with python -B -X utf8 fit.py. Only writes below OUT."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

import sys, os, hashlib, json, warnings, time, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='4'
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parent
A6=ROOT/'A6_MODEL_DIAGNOSTICS_V10'
V=ROOT/'V411_MODEL_OPTIMIZATION'
V12=ROOT/'V412_HYDROCLIMATIC_INFORMATION_DECOMPOSITION'
import numpy as np, pandas as pd, joblib, lightgbm as lgb, sklearn, pyarrow
assert __debug__ and lgb.__version__=='4.6.0'
SEED=20261024
B='block_200km'
META=['event_id','site_id','event_year',B]
END=['E1','E2','E3']
TEMP='temporal_reused'
SCOPES=[(TEMP,'FORWARD')]+[('spatial',str(i)) for i in range(1,6)]
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for data in iter(lambda:f.read(4194304),b''): h.update(data)
        return h.hexdigest()
def digest(values):
    return hashlib.sha256(json.dumps(list(map(str,values)),ensure_ascii=False).encode()).hexdigest()
def csv(name,x):
    pd.DataFrame(x).to_csv(OUT/f'A6_YEAR_{name}.csv',encoding='utf-8-sig',index=False)
def js(p):
    return json.loads(p.read_text('utf-8-sig'))
def log(msg):
    line=datetime.now().isoformat(timespec='seconds')+' '+msg
    with (OUT/'run.log').open('a',encoding='utf8') as f: f.write(line+'\n')
    print(line,flush=True)
def snapshot():
    m=pd.read_csv(A6/'A6_INPUT_SHA256.csv')
    assert m.path.is_unique
    result={}
    for item in m.itertuples():
        relative = Path(item.path.replace(chr(92), '/'))
        evidence_root = ROOT
        if relative.suffix == '.py' and _fd_config.has_value('frozen_code_evidence_root'):
            evidence_root = _fd_config.local_path('frozen_code_evidence_root')
        path = evidence_root / relative
        v=sha(path)
        assert v==item.sha256 and path.stat().st_size==item.bytes,item.path
        result[item.path]=v
    for p in [*A6.rglob('*'),V/'code/optimize_v411.py',V/'code/common_v411.py']:
        if p.is_file():result[str(p.relative_to(ROOT))]=sha(p)
    return result
def save_json(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def parstring(model):
    return dict(re.findall(r'^\[([^:]+): (.*)\]$',model.split('parameters:\n')[-1],re.M))
def prepare():
    global q,configs,sets,orig
    lock=OUT/'input_sha256.json'
    h=snapshot()
    if lock.exists():assert js(lock)==h
    else:save_json(lock,h)
    log(f'{len(h)} input hashes OK')
    assert pd.read_csv(A6/'A6_ACCEPTANCE_QC.csv').status.eq('PASS').all()
    save_json(OUT/'runtime.json',dict(python=sys.version,executable=sys.executable,
        packages={m.__name__:m.__version__ for m in (np,pd,joblib,lgb,sklearn,pyarrow)}))
    configs=pd.read_csv(A6/'A6_ACTUAL_MODEL_CONFIGURATIONS.csv',dtype={'fold':str}).set_index(['endpoint','scope','fold','model'])
    assert len(configs)==36 and configs.index.is_unique
    orig=pd.read_parquet(A6/'A6_EVENT_PREDICTION_DIAGNOSTICS.parquet')
    f=pd.read_parquet(V/'V411_EVENT_PHYSICAL_FEATURES.parquet')
    proc=pd.read_parquet(V/'V411_TRACK_B_PROCESS_FEATURES.parquet')
    sets=js(V/'V411_FEATURE_SETS.json')
    groups=js(V12/'V412_GROUP_COLUMNS.json')
    p1=sets['P1']
    assert p1==groups['A0'] and p1.count('event_year')==1 and len(set(p1))==len(p1)==141
    assert [c for c in p1 if c!='event_year']==sets['P1_NO_YEAR']
    sets={'A':p1,'B':p1+[c for c in proc if c.startswith('process_')]}
    assert len(set(sets['B']))==157 and set(sets['B'][141:])==set(sum([groups[k] for k in ['A1_TEMPERATURE','A2_RADIATION','A3_OTHER']],[]))
    q={}
    for e in END:
        cohort=f.loc[f['target_'+e].notna()]
        d=cohort.merge(proc[proc.endpoint.eq(e)].drop(columns='endpoint'),on='event_id',validate='one_to_one')
        assert np.array_equal(d.event_id,cohort.event_id)
        q[e]=d.set_index('event_id',drop=False)
    save_json(OUT/'features.json',{t:dict(original=c,no_year=[k for k in c if k!='event_year']) for t,c in sets.items()})
def fit(job):
    e,s,k,t=job
    start=time.monotonic()
    name=f'{e}_{s}_{k}_{t}'
    model=t+'_P1_LGB'
    src=V/f'models/{e}/{s}_{k}/{model}'
    dst=OUT/'models'/name
    dst.mkdir(exist_ok=True,parents=True)
    conf=configs.loc[e,s,k,model]
    meta=js(src/'evaluation.json')
    it=meta['iteration']
    assert it==conf.iteration and json.loads(conf.parameters)==meta['parameters'] and meta['model']==model
    cols=sets[t]
    keep=[c for c in cols if c!='event_year']
    prep=joblib.load(src/'preprocessor.joblib')
    cat='lc_prior_igbp_mode'
    assert prep['features']==meta['features']==cols and prep['cat']==[cols.index(cat)]
    assert len(keep)==len(cols)-1==conf.n_features-1 and set(cols)-set(keep)=={'event_year'}
    split=pd.read_parquet(src/'split_ids.parquet')
    fixed=pd.read_parquet(V12/f'frozen_splits/{e}/{s}_{k}.parquet')
    assert split.event_id.is_unique and len(split)==len(fixed) and set(zip(split.event_id,split.role))==set(zip(fixed.event_id,fixed.role))
    d=q[e]
    assert np.array_equal(d.loc[split.event_id,META].values,split[META].values)
    tr,te=[d.loc[split.loc[split.role==r,'event_id']] for r in ['train','test']]
    assert len(tr)==meta['n_train'] and len(te)==meta['test']['n_test'] and len(tr)+len(te)==len(split)
    if s==TEMP:
        assert tr.event_year.between(2001,2020).all() and te.event_year.between(2021,2024).all()
        assert np.array_equal(te.event_id,d.loc[d.event_year>=2021,'event_id'])
    else:
        assert not set(tr[B])&set(te[B]) and not set(tr.site_id)&set(te.site_id) and len(split)==len(d)
    y='target_'+e
    old=pd.read_parquet(src/'predictions.parquet')
    ref=orig[(orig.endpoint==e)&(orig.validation==s)&(orig.fold.astype(str)==k)].set_index('event_id')
    assert ref.index.is_unique and len(ref)==len(te) and np.array_equal(old.event_id,te.event_id)
    assert np.array_equal(te[y],old.observed) and np.array_equal(te[y],ref.loc[te.index,'observed'])
    assert np.array_equal(old.predicted,ref.loc[te.index,t])
    x=tr[keep].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(x,axis=0)
    med=np.where(np.isfinite(med),med,0.)
    mode=tr[cat].mode()
    j=keep.index(cat)
    med[j]=float(mode.iloc[0]) if len(mode) else 0.
    assert np.array_equal(med,np.delete(prep['median'],cols.index('event_year')))
    pars=dict(**meta['parameters'],n_estimators=it,n_jobs=3,random_state=SEED,deterministic=True,force_col_wise=True,verbosity=-1)
    spec=dict(features=keep,median=med.tolist(),cat=[j],params=pars,train_sha256=digest(tr.index),test_sha256=digest(te.index))
    saved=dst/'model.txt'
    done=dst/'complete.json'
    if done.exists():
        assert js(dst/'spec.json')==spec and sha(saved)==js(done)['sha256']
        new=saved.read_text('utf8')
    else:
        log(f'START {name} rounds={it}')
        fit=lgb.LGBMRegressor(**pars)
        fit.fit(np.where(np.isfinite(x),x,med),tr[y],categorical_feature=[j])
        new=fit.booster_.model_to_string()
        saved.write_text(new,encoding='utf8')
        save_json(dst/'spec.json',spec)
    oldtxt=(src/'model.txt').read_text('utf8')
    a,b=parstring(oldtxt),parstring(new)
    assert a['seed']==str(SEED) and a['categorical_feature']==str(cols.index(cat)) and b['categorical_feature']==str(j)
    assert {key for key in set(a)|set(b) if a.get(key)!=b.get(key)}=={'categorical_feature'},[(key,a.get(key),b.get(key)) for key in set(a)|set(b) if a.get(key)!=b.get(key)]
    def replay(txt,fields,fill):
        tree=lgb.Booster(model_str=txt)
        assert tree.num_trees()==it and tree.num_feature()==len(fields)
        z=te[fields].to_numpy(float)
        return tree.predict(np.where(np.isfinite(z),z,fill),num_threads=3)
    err=np.max(abs(replay(oldtxt,cols,prep['median'])-old.predicted))
    assert err<=1e-10
    out=te[META].copy().reset_index(drop=True)
    out['observed']=te[y].to_numpy()
    out['original_'+t]=old.predicted.to_numpy()
    out['no_year_'+t]=replay(new,keep,med)
    assert np.isfinite(out['no_year_'+t]).all()
    out.to_parquet(dst/'predictions.parquet',index=False,compression='zstd')
    row=dict(endpoint=e,scope=s,fold=k,track=t,original_features=len(cols),no_year_features=len(keep),
             removed='event_year',added=0,remaining_order_preserved=True,categorical=cat,cat_index_before=cols.index(cat),cat_index_after=j,
             original_iterations=it,no_year_iterations=it,seed=SEED,n_train=len(tr),n_test=len(te),
             train_id_sha256=spec['train_sha256'],test_id_sha256=spec['test_sha256'],target_sha256=digest(te[y]),
             train_target_sha256=digest(tr[y]),train_only_fill_match=True,split_match=True,targets_equal=True,parameters_match=True,
             original_replay_max_abs_error=err,source=str(src.relative_to(ROOT)),parameters=json.dumps(pars,sort_keys=True))
    save_json(done,dict(sha256=sha(saved),audit=row))
    log(f'OK {name} {time.monotonic()-start:.1f}s')
    return row
if __name__=='__main__':
    prepare()
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for scopes in [SCOPES[:1],SCOPES[1:]]:
            jobs=[(e,s,k,t) for s,k in scopes for e in END for t in 'AB']
            rows.extend(pool.map(fit,jobs))
            csv('FEATURE_AND_SPLIT_AUDIT',rows)
    assert len(rows)==36
    log('All fits and model replays complete')

