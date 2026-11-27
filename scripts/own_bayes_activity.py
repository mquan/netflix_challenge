"""Test whether B4's incremental weight varies with rating history size and movie popularity."""
import importlib.util
from pathlib import Path
import time
import numpy as np
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-bayes-activity-20261127")


def contexts(phase,train):
    user,movie=[ne.history(phase,k) for k in ("user_idxs","item_idxs")]
    u=np.tanh((np.log1p(ne.history(train,"user_cnts")[user])-5)/1.5)
    m=np.tanh((np.log1p(ne.history(train,"item_cnts")[movie])-8)/2)
    return np.column_stack([u,m,u*m])


def main():
    OUT.mkdir(exist_ok=True)
    freeze=stable.read(bayes.OUT/"selection.json")
    assert freeze["selected"]=="B4"
    save(OUT/"protocol.json",dict(parent_selection=ne.sha(bayes.OUT/"selection.json"),
         design="Retain the B4 scalar weight then learn three ridge-shrunk slope adjustments on user activity, movie popularity and their interaction. Half dose; keep effective weight between zero and one.",
         ridge=100,gate="Lower pooled RMSE and improvement on at least four of five held user folds."))
    p4=Path(freeze["arms"]["B4"]["source"])
    assert ne.sha(p4)==freeze["arms"]["B4"]["source_sha256"]
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    p2=Path(recipe["column"])
    assert ne.sha(p2)==recipe["verified_files"]["artifacts/retained-neural/"+p2.name]
    ix=ret.map_rows()
    raw=np.fromfile(p4,"<f4")[ix].astype(float)-np.fromfile(p2,"<f4")[ix]
    y=ne.history("probex","ratings").astype(float)
    folds=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    src=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    b=stable.stable_development(folds,src)
    c=contexts("probex","trainx")
    x=raw[:,None]*c
    def fit(mask):
        d=raw[mask]
        w=float(np.clip(d@(y-b)[mask]/(d@d+100),0,1))
        a=x[mask]
        resid=(y-b)[mask]-w*d
        return w,np.linalg.solve(a.T@a+100*np.eye(3),a.T@resid)
    held=b.copy()
    ctrl=b.copy()
    for k in range(5):
        mask=folds==k
        w,coef=fit(~mask)
        ctrl[mask]+=w*raw[mask]
        held[mask]+=np.clip(w+.5*(c[mask]@coef),0,1)*raw[mask]
    cm=blend.metrics(ne.clipped(ctrl),y,folds)
    np.testing.assert_allclose(cm["folds"],freeze["arms"]["B4"]["known"]["folds"],rtol=0,atol=1e-12)
    score=blend.metrics(ne.clipped(held),y,folds)
    w,coef=fit(np.ones(len(y),bool))
    ok=ret.qualifies(score,cm)
    result=dict(selected="candidate" if ok else "control",control=cm,candidate=score,
                scalar_weight=w,coefficients=coef.tolist(),qualifying_hashes={})
    save(OUT/"selection.json",result)
    print(result["selected"],score["pooled"]-cm["pooled"],flush=True)
    if not ok:
        save(OUT/"freeze.json",result)
        return
    while not (bayes.OUT/"freeze.json").exists():
        time.sleep(60)
    p=Path(src["qualifying_vector"])
    assert ne.sha(p)==src["sha256"]
    qb=np.fromfile(p,"<f4").astype(float)
    q2=ret.OUT/"bayes/model.f32"
    assert ne.sha(q2)==stable.read(blend.OUT/"ablation-06/freeze.json")["qual_sources"]["bayes"]["sha256"]
    qd=np.fromfile(bayes.OUT/"model.f32","<f4").astype(float)-np.fromfile(q2,"<f4")
    b4=bayes.OUT/"selected.f32"
    assert ne.sha(b4)==stable.read(bayes.OUT/"freeze.json")["qualifying_hashes"]["selected"]
    np.testing.assert_array_equal(ne.clipped(qb+w*qd).astype("<f4"),np.fromfile(b4,"<f4"))
    weight=np.clip(w+.5*(contexts("qual","fulltrain")@coef),0,1)
    out=OUT/"selected.f32"
    ne.clipped(qb+weight*qd).astype("<f4").tofile(out)
    result["qualifying_hashes"]["selected"]=ne.sha(out)
    save(OUT/"freeze.json",result)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
