"""Test posterior means from two independent rank-128 Bayesian model configurations."""
import importlib.util
import time
from pathlib import Path
import numpy as np
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-bayesian-average-20261127")


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/"protocol.json",dict(design="Equal mean of B3 and B4, replacing B4 inside the rank-128 minus rank-64 direction. Fit one nonnegative scalar separately on each training fold.",
         gate="Improvement of at least 0.000015 in pooled ProbeX RMSE versus B4 alone and four improving folds. Refit the independently seeded B3 configuration from scratch for 160 sweeps if admitted."))
    ix=ret.map_rows()
    selection=stable.read(bayes.OUT/"selection.json")
    assert selection["selected"]=="B4"
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    p2=Path(recipe["column"])
    assert ne.sha(p2)==recipe["verified_files"]["artifacts/retained-neural/"+p2.name]
    old=np.fromfile(p2,"<f4")[ix].astype(float)
    directions={}
    for name,entry in selection["arms"].items():
        src=Path(entry["source"])
        assert ne.sha(src)==entry["source_sha256"]
        directions[name]=np.fromfile(src,"<f4")[ix].astype(float)-old
    z=.5*(directions["B3"]+directions["B4"])
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    y=ne.history("probex","ratings").astype(float)
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    b=stable.stable_development(f,ref)
    def fit(mask,d):
        x=d[mask]
        return float(np.clip(x@(y-b)[mask]/(x@x+100),0,1))
    def held(d):
        pred=b.copy()
        for k in range(5):
            m=f==k
            pred[m]+=fit(~m,d)*d[m]
        return ne.clipped(pred)
    ctrl=blend.metrics(held(directions["B4"]),y,f)
    np.testing.assert_allclose(ctrl["folds"],selection["arms"]["B4"]["known"]["folds"],rtol=0,atol=1e-12)
    score=blend.metrics(held(z),y,f)
    w=fit(np.ones(len(f),bool),z)
    ok=ret.qualifies(score,ctrl) and score["pooled"]<ctrl["pooled"]-.000015
    report=dict(selected="candidate" if ok else "control",control=ctrl,candidate=score,weight=w,
                training_inventory_sha256=ne.sha(bayes.OUT/"selection.json"),qualifying_hashes={})
    save(OUT/"selection.json",report)
    print(report["selected"],score["pooled"]-ctrl["pooled"],flush=True)
    if ok:
        out3=bayes.refit(OUT,"B3",recipe)
        while not (bayes.OUT/"freeze.json").exists():
            time.sleep(60)
        basepath=Path(ref["qualifying_vector"])
        assert ne.sha(basepath)==ref["sha256"]
        base=np.fromfile(basepath,"<f4").astype(float)
        q2=ret.OUT/"bayes/model.f32"
        assert ne.sha(q2)==stable.read(blend.OUT/"ablation-06/freeze.json")["qual_sources"]["bayes"]["sha256"]
        back=np.fromfile(q2,"<f4")
        b4=np.fromfile(bayes.OUT/"model.f32","<f4").astype(float)-back
        path4=bayes.OUT/"selected.f32"
        assert ne.sha(path4)==stable.read(bayes.OUT/"freeze.json")["qualifying_hashes"]["selected"]
        np.testing.assert_array_equal(ne.clipped(base+b4*selection["arms"]["B4"]["weight"]).astype("<f4"),np.fromfile(path4,"<f4"))
        b3=np.fromfile(out3,"<f4").astype(float)-back
        assert b3.shape==base.shape and np.isfinite(b3).all()
        out=OUT/"selected.f32"
        ne.clipped(base+w*.5*(b3+b4)).astype("<f4").tofile(out)
        report["qualifying_hashes"]["selected"]=ne.sha(out)
    save(OUT/"freeze.json",report)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
        v.verify_audit(OUT,report["qualifying_hashes"])


if __name__=="__main__":
    main()
