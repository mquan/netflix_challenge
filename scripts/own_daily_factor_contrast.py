"""Screen the original J4 per-user-day factor checkpoint against its J3 initialization."""
from pathlib import Path
import numpy as np
from own_pending_integrated import adjustment, ne, stable, ret, blend, save

OUT = Path('artifacts/own-daily-factor-contrast-20261127')
PARENT = Path('experiments/OWN-dated-neighbors-20261127.json')


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Screen one bounded nonnegative ridge-100 coefficient on J4 minus its J3 initialization. Require lower pooled RMSE and four improving held-user folds. Verify the saved checkpoint and reproduce original Probe predictions before a qualifying export.'))
    folder = ne.ROOT/'own-joint-cohort-source-20261126'
    ref = stable.read(folder/'manifest.json')
    src = ref['models']['J3-joint128-reg005']
    assert not ref['query_outcomes_read'] and ne.sha(src['training_receipt'])==src['receipt_sha256']
    checkpoint = stable.read(Path('experiments/J4-joint128-day128.json'))
    cmd = checkpoint['command']
    assert cmd[1]=='joint' and set(cmd[2::2])=={'--data','--model','--init-model','--factors','--day-factors','--iterations','--learning-rate','--regularization','--decay','--patience','--predictions'}
    assert cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
    assert cmd[cmd.index('--init-model')+1]==src['model_artifact']['path']
    assert int(cmd[cmd.index('--day-factors')+1])==128 and checkpoint['exit_code']==0
    assert ne.sha(cmd[cmd.index('--data')+1])==ref['training_data_sha256']
    r = checkpoint['predictions_artifact']
    assert ne.sha(r['path'])==r['sha256'] and ne.sha(src['vector'])==src['vector_sha256']
    ix = ret.map_rows()
    d = np.memmap(r['path'],'<f4','r')[ix].astype(float)-np.memmap(src['vector'],'<f4','r')[ix]
    f = ne.user_folds(ne.history('probex','user_idxs'))
    y = ne.history('probex','ratings').astype(float)
    p = stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base = np.load(p['known_vector'])
    ctrl = blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    held,w,cand = adjustment(base,d,y,f)
    ok = ret.qualifies(cand,ctrl)
    rec = dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,weight=w,
               parent_sha256=p['selected_sha256'],model=checkpoint['model_artifact'],source=r,
               reference_sha256=src['vector_sha256'])
    if ok:
        np.save(OUT/'known-selected.npy',held)
        rec['known_sha256']=ne.sha(OUT/'known-selected.npy')
    save(OUT/'selection.json',rec)


if __name__=='__main__':
    main()
