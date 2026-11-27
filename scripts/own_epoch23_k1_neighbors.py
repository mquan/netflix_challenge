"""Test K1 neighborhood residuals with weights conditioned on rating support."""
from pathlib import Path
import numpy as np
import own_cohort_refits as cohort
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

PARENT=Path('experiments/OWN-integrated-activity-epoch23-20261127.json')
ROOT=Path('artifacts/own-epoch23-k1-neighbors-20261127')
RESULT=Path('experiments/OWN-epoch23-k1-neighbors-20261127.json')


def main():
    parent=stable.read(PARENT)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    base=np.load(parent['known_vector'])
    src=cohort.inputs()
    arm=src['knn']
    assert arm['selected']=='candidate'
    original=joint.read_float(cohort.bayes.BANK/'068.f32',arm['source_sha256'])
    anchor=joint.read_float(src['k1']['vector'],src['k1']['vector_sha256'])
    ix=ret.map_rows()
    d=original[ix].astype(float)-anchor[ix]
    held,ctrl,score,w,ok=screen(parent,base,d)
    rec=dict(model='Activity-weighted K1 user-neighborhood correction on epoch23',parent_sha256=parent['selected_sha256'],
             source_sha256=arm['source_sha256'],reference_sha256=src['k1']['vector_sha256'],
             development=score,control=ctrl,weights=w.tolist(),accepted=bool(ok))
    if ok:
        delta=cohort.qualifying(['knn'],src)[:,0]
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,delta,w)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
