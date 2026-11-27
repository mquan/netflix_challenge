"""Compare frozen qualifying scores with paired, user-clustered RMSE intervals."""
import argparse
import gzip
from pathlib import Path
import numpy as np

import own_calibration_groups as groups
from own17x_cf96_followup import LABEL_SHA


def main(model, references, output):
    ne = groups.ne
    assert ne.sha(ne.LABELS)==LABEL_SHA
    with gzip.open(ne.LABELS,'rt') as stream:
        assert stream.readline().strip()=='rating,is_test'
        labels = np.loadtxt(stream,delimiter=',',dtype='i2')
    users = ne.history('qual','user_idxs')
    current = groups.vector(model,False)
    assert len(current)==len(users)==len(labels)
    comparisons = {}
    for name in references:
        base = groups.vector(name,False)
        outcomes = {}
        for k in range(2):
            select = labels[:,1]==k
            actual = labels[select,0]
            a = (base[select]-actual)**2
            b = (current[select]-actual)**2
            ra,rb = np.sqrt(a.mean()),np.sqrt(b.mean())
            for tag,score in [(name,ra),(model,rb)]:
                expected = groups.read(tag)['qualifying'][f'source{k}']
                assert expected['rows']==len(a) and abs(expected['rmse']-score)<1e-12
            influence = (b-b.mean())/(2*rb)-(a-a.mean())/(2*ra)
            u = users[select]
            totals = np.bincount(u,weights=influence)
            clusters = np.count_nonzero(np.bincount(u))
            se = np.linalg.norm(totals)*np.sqrt(clusters/(clusters-1))/len(a)
            delta = rb-ra
            outcomes[f'source{k}'] = dict(delta=delta,interval=[delta-1.96*se,delta+1.96*se],users=clusters)
        comparisons[name] = dict(hash=groups.read(name)['selected_sha256'],scores=outcomes)
    groups.save(output,dict(model=model,model_hash=groups.read(model)['selected_sha256'],
                comparisons=comparisons,interpretation='Paired user-clustered 95% normal intervals conditional on frozen forecasts and exploratory model selection.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('references',nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    main(args.model,args.references,args.output)
