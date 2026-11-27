"""Test the incremental residual prediction of the original K1 user-neighborhood model."""
import importlib.util
from pathlib import Path
import subprocess
import numpy as np
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_retained_history as ret
import own_supported_stack as stable
import own_overnight_blend as blend
from own_session_factor import save

OUT=Path("artifacts/own-k1-neighborhood-20261127")


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/"protocol.json",dict(model="K1 plus conditional user-user residual neighbors",
          rule="One nonnegative scalar on the original user-neighbor minus K1 prediction. Require lower pooled and four better held-user folds. Qualifying forecast uses the exact same fitted K1 and rating histories.",
          inputs="Locally trained K1 and its own user-knn replay."))
    r=stable.read(Path("experiments/R8-C-uknn-K1.json"))
    ds=Path("data/processed/netflix.bin")
    assert r["inputs"][str(ds)]["sha256"]==ne.sha(ds)
    src=bayes.BANK/"068.f32"
    assert ne.sha(src)==r["predictions_artifact"]["sha256"]
    args=r["command"]
    assert args[1:6]==["user-knn","--data",str(ds),"--joint-model","artifacts/K1-joint256.bin"] and "--base-train" not in args
    entry=stable.read(ne.ROOT/"own-joint-cohort-source-20261126/manifest.json")["models"]["K1-joint256-reg02-d97-mt"]
    assert ne.sha(Path(entry["training_receipt"]))==entry["receipt_sha256"]
    assert ne.sha(Path(entry["model_artifact"]["path"]))==entry["model_artifact"]["sha256"]
    assert ne.sha(Path(entry["vector"]))==entry["vector_sha256"]
    k1=np.fromfile(entry["vector"],"<f4")
    original=np.fromfile(src,"<f4")
    ix=ret.map_rows()
    d=original[ix].astype(float)-k1[ix]
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    y=ne.history("probex","ratings").astype(float)
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    p=Path(ref["qualifying_vector"]);assert ne.sha(p)==ref["sha256"]
    b=stable.stable_development(f,ref)
    def fit(mask):
        x=d[mask]
        return float(np.clip(x@(y-b)[mask]/(x@x+100),0,1))
    held=b.copy()
    for k in range(5):
        mask=f==k
        held[mask]+=fit(~mask)*d[mask]
    ctrl=blend.metrics(b,y,f);score=blend.metrics(ne.clipped(held),y,f)
    w=fit(np.ones(len(f),bool))
    good=ret.qualifies(score,ctrl)
    result=dict(selected="candidate" if good else "control",weight=w,control=ctrl,candidate=score,
                source_sha256=ne.sha(src),parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",result)
    print(result["selected"],score["pooled"]-ctrl["pooled"],flush=True)
    if good:
        subprocess.run(["make","build/netflix"],check=True)
        queries=ne.ROOT/"own-joint-cohort-source-20261126/zero-queries.bin"
        output=OUT/"combined.f32"
        subprocess.run(["build/netflix","user-knn","--data",str(ds),"--joint-model",entry["model_artifact"]["path"],
                        "--predictions",str(output),"--append-unlabeled-queries",str(queries),"--threads","3"],check=True)
        v=np.fromfile(output,"<f4")
        assert v.shape==k1.shape and np.isfinite(v).all()
        gap=np.abs(v[:len(original)]-original)
        result["probe_replay_max_difference"]=float(gap.max())
        assert gap.max()<.0003 and np.sqrt(np.mean(gap.astype(float)**2))<2e-6
        qb=np.fromfile(p,"<f4").astype(float)
        ne.clipped(qb+w*(v[len(original):].astype(float)-k1[len(original):])).astype("<f4").tofile(OUT/"selected.f32")
        result["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",result)
    if good:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
        t.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
