"""Fixed 200-km inference using the actual V49 bootstrap index draws."""
import numpy as np
import pandas as pd

from core_a2 import OUT,V49,EPS,LAGS,PLATFORMS,parquet,save
from reconstruct_a2 import COMPONENTS

B=1000
SEED=20261024
BLOCK="block_200km"
KEY=["eid","event_id","site_id",BLOCK,"year","lag_group"]


def resampling():
    with np.load(V49/"V49_BLOCK200_E1_E3_COMMON_DRAWS.npz") as f, np.load(
            V49/"V49_BLOCK200_E2_MAIN_COMMON_MIN1_DRAWS.npz") as e:
        ids=f["block_ids"]
        ix=f["indices"]
        assert np.array_equal(ids,e["cluster_ids"]) and np.array_equal(ix,e["cluster_indices"])
        official={"E1":f["estimates"][:,0],"E2":e["estimates"],"E3":f["estimates"][:,1]}
    assert ix.shape==(B,len(ids))
    rebuilt=np.random.default_rng(SEED).integers(0,len(ids),size=ix.shape)
    assert np.array_equal(rebuilt,ix)
    weights=np.zeros(ix.shape,np.int16)
    for i,row in enumerate(ix):
        weights[i]=np.bincount(row,minlength=len(ids))
    assert (weights.sum(axis=1)==len(ids)).all()
    return pd.Index(ids),weights,official


def event_level(ep,endpoint,model):
    keep=ep if model=="M0" else ep[ep.m1_eligible]
    assert not keep.duplicated(["eid","source"]).any()
    metrics={"PRE":"restricted_PRE" if model=="M2" else "PRE","POST1":"POST1","effect":model}
    for k in COMPONENTS[endpoint]:
        metrics.update({f"{k}_PRE":f"{k}_restricted_PRE" if model=="M2" else f"{k}_PRE",
                        f"{k}_POST1":f"{k}_POST1",
                        f"{k}_change":f"{k}_restricted_change" if model=="M2" else f"{k}_change"})
    counts=dict(pre_date_refs=("restricted_pre_days" if model=="M2" else "pre_days","sum"),
                post_date_refs=("post_days","sum"),n_event_platforms=("source","size"))
    means={k:(v,"mean") for k,v in metrics.items()}
    e=keep.assign(TERRA=keep.source.eq("TERRA"),AQUA=keep.source.eq("AQUA")).groupby(KEY,sort=True).agg(
        **means,**counts,TERRA=("TERRA","any"),AQUA=("AQUA","any")).reset_index()
    assert not e.eid.duplicated().any()
    return e


def sample_count(e):
    return dict(n_events=len(e),n_sites=e.site_id.nunique(),n_blocks=e[BLOCK].nunique(),
                n_event_platforms=int(e.n_event_platforms.sum()),n_TERRA_EP=int(e.TERRA.sum()),n_AQUA_EP=int(e.AQUA.sum()),
                n_events_both_platforms=int((e.TERRA&e.AQUA).sum()),n_events_TERRA_only=int((e.TERRA&~e.AQUA).sum()),
                n_events_AQUA_only=int((~e.TERRA&e.AQUA).sum()),
                n_PRE_date_refs=int(e.pre_date_refs.sum()),n_POST1_date_refs=int(e.post_date_refs.sum()))


def draw(e, field, ids, weights):
    s=e.groupby(BLOCK)[field].agg(["sum","count"]).reindex(ids,fill_value=0)
    den=weights@s["count"].to_numpy()
    num=weights@s["sum"].to_numpy()
    return np.divide(num,den,out=np.full(B,np.nan),where=den>0)


def interval(val,n_blocks):
    v=val[np.isfinite(val)]
    lo,hi=np.quantile(v,[.025,.975]) if len(v) and n_blocks>=5 else (np.nan,np.nan)
    status="POINT_ONLY_FEWER_THAN_FIVE_BLOCKS" if n_blocks<5 else "NOMINAL95_BLOCK_PERCENTILE"
    if len(v)!=B: status+=";NONFINITE_DRAWS_EXCLUDED"
    return dict(ci_low=lo,ci_high=hi,n_finite_draws=len(v),B=B,seed=SEED,block_size_km=200,
                interval="POINTWISE_2.5_AND_97.5_PERCENTILE_200KM_BLOCKS",interval_status=status)


def main():
    ep=pd.read_parquet(OUT/"A2_EVENT_PLATFORM_RESTRICTED_PRE.parquet")
    ids,w,official=resampling()
    assert ep[BLOCK].isin(ids).all()
    estimates,contrasts,lags,all_event,ledger,checks=[],[],[],[],[],[]
    for endpoint, src in ep.groupby("endpoint"):
        arms={model:event_level(src,endpoint,model) for model in ("M0","M1","M2")}
        m0,m1,m2=[arms[k] for k in ("M0","M1","M2")]
        assert m1[KEY+["post_date_refs","TERRA","AQUA","POST1"]].equals(
            m2[KEY+["post_date_refs","TERRA","AQUA","POST1"]])
        assert m1.eid.isin(m0.eid).all()
        err=float(abs((m2.effect-m1.effect)-(m1.PRE-m2.PRE)).max())
        assert err<EPS
        d={k:draw(e,"effect",ids,w) for k,e in arms.items()}
        bb=float(np.max(np.abs(d["M0"]-official[endpoint])))
        assert bb<EPS
        checks.extend([dict(check="V49_FROZEN_BLOCK_DRAWS_MATCH",endpoint=endpoint,value_max_abs_error=bb,status="PASS"),
                       dict(check="COMMON_EVENT_PLATFORM_FIXED_POST1_EVENT_LEVEL",endpoint=endpoint,
                            n_events=len(m2),value_max_abs_error=err,status="PASS")])
        for k,e in arms.items():
            counts=sample_count(e)
            frac=len(e)/len(m0)
            epfrac=counts["n_event_platforms"]/len(src)
            estimates.append(dict(endpoint=endpoint,model=k,**counts,event_retention=frac,event_platform_retention=epfrac,
                                  site_retention=e.site_id.nunique()/m0.site_id.nunique(),effect_C=e.effect.mean(),
                                  PRE_C=e.PRE.mean(),POST1_C=e.POST1.mean(),
                                  **{a+"_C":e[a].mean() for a in e if a.endswith(("_PRE","_POST1","_change"))},
                                  **interval(d[k],counts["n_blocks"])))
            ledger.append(pd.DataFrame(dict(endpoint=endpoint,scope="COMMON_PRE",comparison=k,draw=np.arange(1,B+1),estimate=d[k])))
            all_event.append(e.assign(endpoint=endpoint,model=k))
        decom=(m2.effect.mean()-m0.effect.mean())-((m1.effect.mean()-m0.effect.mean())+
                                                    (m2.effect.mean()-m1.effect.mean()))
        bd=np.nanmax(abs((d["M2"]-d["M0"])-((d["M1"]-d["M0"])+(d["M2"]-d["M1"]))))
        assert abs(decom)<EPS and bd<EPS
        checks.append(dict(check="DECOMPOSITION_POINT_AND_DRAW_IDENTITY",endpoint=endpoint,
                           value_max_abs_error=max(abs(decom),float(bd)),status="PASS"))
        for name,left,right in (("D_composition","M1","M0"),("D_reference","M2","M1"),("D_total","M2","M0")):
            nmin=min(arms[left][BLOCK].nunique(),arms[right][BLOCK].nunique())
            vals=d[left]-d[right]
            effect_left,effect_right=arms[left].effect.mean(),arms[right].effect.mean()
            contrasts.append(dict(endpoint=endpoint,scope="COMMON_PRE",contrast=name,left=left,right=right,
                                  estimate_C=effect_left-effect_right,left_estimate_C=effect_left,
                                  right_estimate_C=effect_right,endpoint_direction_changes=np.sign(effect_left)!=np.sign(effect_right),
                                  n_events_left=len(arms[left]),n_events_right=len(arms[right]),
                                  n_blocks_left=arms[left][BLOCK].nunique(),n_blocks_right=arms[right][BLOCK].nunique(),
                                  shared_block_draws=True,identical_platform_support=(name=="D_reference"),**interval(vals,nmin)))
            ledger.append(pd.DataFrame(dict(endpoint=endpoint,scope="COMMON_PRE",comparison=name,draw=np.arange(1,B+1),estimate=vals)))
        metrics=["effect","PRE","POST1"]+[k for k in m0 if k.endswith(("_PRE","_POST1","_change"))]
        l_draw={}
        for l in LAGS:
            z=m0[m0.lag_group.eq(l)]
            counts=sample_count(z)
            counts.update(n_blocks_without_support=int(len(ids)-counts["n_blocks"]))
            for field in metrics:
                vals=draw(z,field,ids,w)
                lags.append(dict(endpoint=endpoint,lag_group=l,metric=field,estimate_C=z[field].mean(),
                                 **counts,**interval(vals,counts["n_blocks"])))
                if field=="effect":
                    l_draw[l]=(vals,z)
                    ledger.append(pd.DataFrame(dict(endpoint=endpoint,scope="LAG_POST1",comparison=l,draw=np.arange(1,B+1),estimate=vals)))
        lo0,z0=l_draw[LAGS[0]]
        for l in LAGS[1:]:
            v,z=l_draw[l]
            vals=v-lo0
            contrasts.append(dict(endpoint=endpoint,scope="LAG_POST1",contrast=l+"-L0",left=l,right="L0",
                                  estimate_C=z.effect.mean()-z0.effect.mean(),left_estimate_C=z.effect.mean(),
                                  right_estimate_C=z0.effect.mean(),n_events_left=len(z),n_events_right=len(z0),
                                  n_blocks_left=z[BLOCK].nunique(),n_blocks_right=z0[BLOCK].nunique(),shared_block_draws=True,
                                  **interval(vals,min(z[BLOCK].nunique(),z0[BLOCK].nunique()))))
            ledger.append(pd.DataFrame(dict(endpoint=endpoint,scope="LAG_POST1",comparison=l+"-L0",
                                            draw=np.arange(1,B+1),estimate=vals)))
    save("A2_M0_M1_M2_EFFECT_SUMMARY.csv",estimates)
    save("A2_PAIRED_BOOTSTRAP_CONTRASTS.csv",contrasts)
    save("A2_RECOVERY_LAG_RESPONSE.csv",lags)
    parquet("A2_EVENT_EQUAL_SENSITIVITY_EFFECTS.parquet",pd.concat(all_event,ignore_index=True))
    parquet("A2_FIXED_BLOCK_BOOTSTRAP_DRAWS.parquet",pd.concat(ledger,ignore_index=True))
    old=pd.read_csv(OUT/"A2_ACCEPTANCE_QC.csv")
    save("A2_ACCEPTANCE_QC.csv",pd.concat([old[~old.check.isin([i["check"] for i in checks])],
                                        pd.DataFrame(checks)],ignore_index=True))


if __name__=="__main__":
    main()

