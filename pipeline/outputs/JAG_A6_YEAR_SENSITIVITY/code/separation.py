"""Invoke the frozen A6 split and exact-key audit with all writes redirected here."""
from fit import *
sys.path.insert(0,str(A6/'code'))
import core_a6 as core
core.OUT=OUT/'separation'
core.OUT.mkdir(exist_ok=True)
import leakage_a6 as leak

def run():
    assert core.OUT.parent==OUT and leak.OUT==core.OUT
    f=pd.read_parquet(V/'V411_EVENT_PHYSICAL_FEATURES.parquet',columns=META+['anchor']+['target_'+e for e in END])
    splits={}
    for e in END:
        for s,k in sorted(SCOPES):
            src=V/f'models/{e}/{s}_{k}'
            part=pd.read_parquet(src/'A_P1_LGB/split_ids.parquet')
            pd.testing.assert_frame_equal(part,pd.read_parquet(src/'B_P1_LGB/split_ids.parquet'))
            splits[e,s,k]=part
            if s==TEMP and e!='E2':
                expected=f.loc[f['target_'+e].notna()&(f.event_year<=2020)&((f.anchor+pd.Timedelta(days=10))<pd.Timestamp('2021-01-01')),'event_id']
                assert np.array_equal(expected,part.loc[part.role=='train','event_id'])
    leak.audit_leakage(f,splits,None)
    core.csv('ACCEPTANCE_QC',core.QC)
    lock=js(OUT/'input_sha256.json')
    for item in core.INPUTS.values():assert lock[item['path']]==item['sha256']
    for file in ['A6_TRAIN_TEST_LEAKAGE_AUDIT.csv','A6_LEAKAGE_EXCEPTION_INDEX.csv','A6_SHARED_SITE_DAY_DIFFERENT_PLATFORM_KEYS.csv','A6_ROLLING_VALIDATION_REPLAY.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(core.OUT/file),pd.read_csv(A6/file),check_exact=True)
    results=pd.read_csv(core.OUT/'A6_TRAIN_TEST_LEAKAGE_AUDIT.csv')
    audit=results[results.check=='exact training/test observation keys']
    assert len(audit)==24 and audit.status.eq('PASS').all()
    assert not audit.exact_shared_keys.any() and not audit.training_events_at_or_after_cutoff.any()
    log(f'Exact observation-key and split audit reproduced, {len(core.QC)} checks')
if __name__=='__main__':run()

