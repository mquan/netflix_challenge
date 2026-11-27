"""Condition the local Gaussian process correction on its observed neighbor support."""
from pathlib import Path
import importlib.util
import numpy as np
import own_gp_contrast as gp
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-gp-support-20261127')
PARENT=Path('experiments/OWN-profile-gp-20261127.json')


class Signals:
    def __init__(self,parent):
        original=stable.read(Path('experiments/GP-implicit-outputs.json'))['outputs']
        self.raw=[]
        hashes={}
        for name in ('base','0','1','2','3','support','strongest','effective-neighbors'):
            path=gp.OUT/f'gp.{name}.f32'
            x=np.memmap(path,'<f4','r')
            assert len(x)==4225526 and np.isfinite(x).all()
            hashes[name]=ne.sha(path)
            if name in ('0','1','2','3'):
                source=Path(f'artifacts/gp-c4/implicit.{name}.f32')
                assert ne.sha(source)==original[str(source)]['sha256']
                np.testing.assert_array_equal(x[:1408395],np.memmap(source,'<f4','r'))
            self.raw.append(x)
        assert hashes['base']==parent['reference_sha256'] and hashes['1']==parent['raw_sha256']
        self.hashes=hashes

    def block(self,rows):
        anchor,low,mid,high,avg,mass,strong,count=[v[rows].astype(float) for v in self.raw]
        core=mid-anchor
        return np.column_stack((core*np.tanh(np.log1p(mass)-1),
            core*(4*strong-1).clip(-1,2),core*((count-20)/12).clip(-2,1),
            core*(anchor-3.5).clip(-2,1.5),low-mid,high-mid,avg-mid))


def fit(x,error):
    gram=x.T@x
    w=np.linalg.solve(gram+120*np.eye(x.shape[1]),x.T@error)
    return w


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Add interactions of the implicit GP correction with similarity mass, strongest match, effective neighbors and base score. Include contrasts between the four previously generated GP predictors. Cross-fit ridge 120 on held users, apply half dose and clip the absolute change at .08. Require lower pooled error and at least four improved user folds.'))
    parent=stable.read(PARENT)
    s=Signals(parent)
    ix=ret.map_rows()
    x=s.block(ix)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    base=np.load(parent['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],rtol=0,atol=1e-12)
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=np.clip(.5*(x[val]@fit(x[~val],(y-base)[~val])),-.08,.08)
    held=ne.clipped(held)
    cand=blend.metrics(held,y,f)
    ok=ret.qualifies(cand,ctrl)
    w=fit(x,y-base)
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,weights=w.tolist(),
             signals=s.hashes,parent_sha256=parent['selected_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',rec)
    if ok:
        path=Path(parent['qualifying_vector'])
        assert ne.sha(path)==parent['selected_sha256']
        qb=np.fromfile(path,'<f4').astype(float)
        for i in range(0,len(qb),32768):
            end=min(i+32768,len(qb))
            xx=s.block(slice(1408395+i,1408395+end))
            qb[i:end]+=np.clip(.5*(xx@w),-.08,.08)
        ne.clipped(qb).astype('<f4').tofile(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy',held)
        rec['qualifying_hashes']['selected']=ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json',rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec['qualifying_hashes'])


if __name__=='__main__':
    main()
