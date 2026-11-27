"""Learn a movie basis from off-diagonal covariance of target-removed CF96 errors."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import numpy as np
from scipy.sparse import csr_matrix
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as parent
import own_transition as transition
from own_session_factor import save

OUT=Path("artifacts/own-residual-spectrum-20261127")
RANK=32


def features(lib,train,query):
    err,_=transition.loo(train)
    i,d,uc,ic=[ne.history(train,k) for k in ("item_idxs","dates","user_cnts","item_cnts")]
    off=np.r_[0,uc.cumsum()].astype("i")
    query_arrays=[ne.history(query,k) for k in ("user_idxs","item_idxs","dates")]
    assert d.min()>=0 and d.max()<4096 and query_arrays[2].min()>=0 and query_arrays[2].max()<4096
    scale=(ic.astype(float)+60)**-.4
    row_scale=(uc.astype(float)+12)**-.3
    values=np.empty_like(err)
    diagonal=np.zeros(len(ic))
    for j in range(0,len(uc),2048):
        end=min(j+2048,len(uc))
        sl=slice(off[j],off[end])
        values[sl]=err[sl]*scale[i[sl]]*np.repeat(row_scale[j:end],uc[j:end])
        diagonal+=np.bincount(i[sl],weights=values[sl]**2,minlength=len(ic))
    a=csr_matrix((values,i.astype("i"),off),shape=(len(uc),len(ic)),copy=False)
    # Positive eigenmodes of the off-diagonal matrix capture cross-movie residual correlations.
    diagonal=diagonal.astype("f")
    q=np.random.default_rng(275903).normal(size=(len(ic),RANK+16)).astype("f")
    def multiply(q):
        return a.T@(a@q)-diagonal[:,None]*q
    for _ in range(7):
        q=np.linalg.qr(multiply(q))[0]
    v=multiply(q)
    cross=q.T@v
    val,vec=np.linalg.eigh((cross+cross.T)*.5)
    assert val[-RANK]>0
    basis=(q@vec[:,-RANK:])/(ic[:,None]+60.)**.6
    basis/=np.sqrt(np.average(basis*basis,axis=0,weights=ic))
    basis/=np.maximum(1,np.linalg.norm(basis,axis=1,keepdims=True)/(2*RANK**.5))
    basis=np.ascontiguousarray(basis,"f")
    del a,values
    result=np.zeros((len(query_arrays[0]),2),"f")
    code=lib.spectral_predict(len(uc),RANK,len(result),*[z.ctypes.data for z in (off,i,d,err,basis,*query_arrays,result)])
    assert code==0 and np.isfinite(result).all()
    np.save(OUT/(query+".npy"),result)
    print(query,"residual eigenvalues",val[-RANK],val[-1],flush=True)
    return result.astype(float)


def main():
    OUT.mkdir(exist_ok=True)
    source=Path(__file__).with_suffix(".cpp")
    save(OUT/"protocol.json",dict(rank=RANK,seed=275903,source_sha256=ne.sha(source),
         design="Off-diagonal target-removed CF96 residual Gram, 32 positive movie axes, global and recency-weighted per-user ridge posteriors.",
         selection="Ridge 600 on the two features, half-dose capped at 0.06 stars. Require lower pooled RMSE and at least four positive user folds."))
    dll=OUT/"spectrum.dylib"
    subprocess.run(["c++","-O3","-std=c++17","-Wno-deprecated-declarations","-shared","-fPIC",str(source),
                    "-framework","Accelerate","-o",str(dll)],check=True)
    lib=ctypes.CDLL(str(dll.resolve()))
    lib.spectral_predict.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*9
    ref=parent.read(parent.RECEIPT)["stable_subspace_diagnostic"]
    p=Path(ref["qualifying_vector"]);assert ne.sha(p)==ref["sha256"]
    y=ne.history("probex","ratings").astype(float)
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    b=parent.stable_development(f,ref)
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl["folds"],ref["development"][ref["selected"]]["folds"],rtol=0,atol=1e-12)
    x=features(lib,"trainx","probex")
    def fit(mask):
        a=x[mask]
        return np.linalg.solve(a.T@a+600*np.eye(2),a.T@(y-b)[mask])
    held=b.copy()
    for k in range(5):
        mask=f==k
        held[mask]+=.5*(x[mask]@fit(~mask)).clip(-.12,.12)
    w=fit(np.ones(len(y),bool))
    cand=blend.metrics(ne.clipped(held),y,f)
    ok=ret.qualifies(cand,ctrl)
    result=dict(control=ctrl,candidate=cand,selected="candidate" if ok else "control",weights=w.tolist(),
                probex_sha256=ne.sha(OUT/"probex.npy"),parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",result)
    if ok:
        q=features(lib,"fulltrain","qual")
        base=np.fromfile(p,"<f4").astype(float)
        ne.clipped(base+.5*(q@w).clip(-.12,.12)).astype("<f4").tofile(OUT/"selected.f32")
        result["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",result)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
        verifier.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
