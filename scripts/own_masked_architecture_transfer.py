"""Test the activity-dependent difference between two verified masked-history predictors."""
from pathlib import Path
import numpy as np
from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-masked-architecture-transfer-20261127')
RESULT=Path('experiments/OWN-masked-architecture-transfer-20261127.json')


def main(pair='architecture'):
    pairs = {
        'architecture': ('A2h-snapshot-4-8', 'MT8-fixed7'),
        'snapshot': ('A2h-snapshot-4-8', 'A2h-snapshot-3-6'),
        'seed': ('MT8-fixed7', 'MT3-fixed7'),
    }
    names = pairs[pair]
    root = Path(str(ROOT).replace('architecture', pair))
    result = Path(str(RESULT).replace('architecture', pair))
    parent=stable.read(PARENT)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    snapshots=[]
    reports=[]
    ix=ret.map_rows()
    for name in names:
        folder=ret.QUAL/name
        r=stable.read(folder/'report.json')
        assert r['state']=='complete' and r['training_requested'] and r['config']['objective']=='masked'
        assert r['dataset_manifest_sha256']==ne.sha(ret.QUAL/'dataset/manifest.json')
        raw=joint.read_float(r['column'],r['column_sha256'])
        assert len(raw)==1408395
        snapshots.append(raw[ix].astype(float))
        reports.append(r)
    if pair == 'snapshot':
        assert reports[0]['config'] == reports[1]['config']
    if pair == 'seed':
        assert reports[0]['config']['seed'] != reports[1]['config']['seed']
        for key in ('context', 'objective', 'representation', 'loss', 'rank', 'hidden', 'time_bins'):
            assert reports[0]['config'][key] == reports[1]['config'][key]
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),snapshots[0]-snapshots[1])
    rec=dict(model=f'{names[0]} minus {names[1]} by rating counts',parent_sha256=parent['selected_sha256'],
             training_reports={n:ne.sha(ret.QUAL/n/'report.json') for n in names},control=ctrl,
             development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        a,b=[joint.read_float(ret.QUAL/n/'model.f32',r['predictions_sha256']) for n,r in zip(names,reports)]
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        assert len(a)==len(b)==len(q)
        freeze(root,rec,held,q,a.astype(float)-b,w)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=['architecture', 'snapshot', 'seed'], default='architecture')
    main(parser.parse_args().pair)
