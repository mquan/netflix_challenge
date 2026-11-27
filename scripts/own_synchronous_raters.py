"""Test film/date fingerprint neighbors against the frozen own-model winner."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import numpy as np
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as parent
from own_session_factor import save

OUT=Path("artifacts/own-synchronous-raters-20261127")


def design(lib,train,query,base):
    users=ne.history(train,"user_cnts")
    offsets=np.r_[0,users.cumsum()].astype("i")
    data=[offsets,*[ne.history(train,k) for k in ("user_idxs","item_idxs","dates","ratings")],
          *[ne.history(query,k) for k in ("user_idxs","item_idxs","dates")]]
    assert [v.dtype.name for v in data]==["int32","int32","int16","int16","int8","int32","int16","int16"]
    assert offsets[-1]==len(data[1]) and len(data[5])==len(base)
    for start in range(1,len(data[1]),1000000):
        end=min(start+1000000,len(data[1]))
        assert np.all((data[1][start:end]!=data[1][start-1:end-1])|
                      (data[2][start:end]>data[2][start-1:end-1]))
    x=np.zeros((len(base),12),"f")
    lib.sync_features(len(users),len(ne.history(train,"item_cnts")),len(x),*[v.ctypes.data for v in (*data,x)])
    for k in range(0,12,3):
        x[:,k+1]-=x[:,k]*base
        x[:,k+2]-=x[:,k]*base
    assert np.isfinite(x).all()
    return x.astype(float)


def main():
    OUT.mkdir(exist_ok=True)
    source=Path(__file__).with_suffix(".cpp")
    save(OUT/"protocol.json",dict(matches="At least two shared film/date pairs with at most twenty raters per pair; score the target movie only from observed neighbor ratings.",
         calibration="Ridge penalty 100, fixed 0.5 dose, 0.12 star cap. Five user folds, require pooled and four fold gains.",
         source_sha256=ne.sha(source)))
    binary=OUT/"neighbors.dylib"
    subprocess.run(["c++","-std=c++17","-shared","-fPIC","-O3",str(source),"-o",str(binary)],check=True)
    lib=ctypes.CDLL(str(binary.resolve()))
    lib.sync_features.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*9
    lib.sync_features.restype=None
    ref=parent.read(parent.RECEIPT)["stable_subspace_diagnostic"]
    path=Path(ref["qualifying_vector"])
    assert ne.sha(path)==ref["sha256"]
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    y=ne.history("probex","ratings").astype(float)
    b=parent.stable_development(f,ref)
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl["folds"],ref["development"][ref["selected"]]["folds"],atol=1e-12,rtol=0)
    x=design(lib,"trainx","probex",b)
    def fit(mask):
        a=x[mask]
        return np.linalg.solve(a.T@a+100*np.eye(12),a.T@(y-b)[mask])
    held=b.copy()
    for k in range(5):
        test=f==k
        held[test]+=.5*(x[test]@fit(~test)).clip(-.12,.12)
    scores=blend.metrics(ne.clipped(held),y,f)
    ok=ret.qualifies(scores,ctrl)
    weights=fit(np.ones(len(y),bool))
    rec=dict(control=ctrl,candidate=scores,coverage=float((x[:,0]>0).mean()),weights=weights.tolist(),
             selected="candidate" if ok else "control",parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",rec)
    if ok:
        qb=np.fromfile(path,"<f4").astype(float)
        qx=design(lib,"fulltrain","qual",qb)
        ne.clipped(qb+.5*(qx@weights).clip(-.12,.12)).astype("<f4").tofile(OUT/"selected.f32")
        rec["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
        v.verify_audit(OUT,rec["qualifying_hashes"])
    print(rec,flush=True)


if __name__=="__main__":
    main()
