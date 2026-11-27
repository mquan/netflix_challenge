"""Test a denoising AutoRec correction and refit the fixed winning historical epoch if admitted."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import numpy as np
from production_neural import validate_dataset
import own_retained_history as ret
import own_supported_stack as stable
import own_overnight_blend as blend
import own_neighbor_experiment as ne
from own_session_factor import save

OUT=Path("artifacts/own-autorec-contrast-20261127")


def anchor(phase):
    freeze=stable.read(blend.OUT/"ablation-06/freeze.json")
    source=freeze[phase+"_sources"]["retained"]
    assert not freeze["qualifying_labels_used_for_fitting"]
    assert stable.read(ret.OUT/"freeze.json")["models"][:5]==list(ret.MODELS)
    path=Path(source["path"])
    assert ne.sha(path)==source["sha256"]
    return np.load(path,mmap_mode="r").mean(axis=1,dtype=float)


def main():
    OUT.mkdir(exist_ok=True)
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    save(OUT/"protocol.json",dict(parent=ref["sha256"],model="A3, locally trained denoising AutoRec",
         directions=["A3 minus parent","A3 minus mean of five own masked-history forecasts"],
         admission="One nonnegative ridge weight per direction, capped at 1. Select minimum pooled RMSE among separately screened directions improving pooled and four folds. Refit at original epoch 44."))
    rec=stable.read(Path("experiments/A3-autorec512-reg.json"))
    src=Path("../netflix_independent_ensemble/artifacts/independent-ensemble/bank/columns/036.f32")
    dataset=Path("data/processed/netflix.bin")
    assert rec["command"][1]=="scripts/autorec.py" and rec["inputs"]=={str(dataset):{"sha256":ne.sha(dataset),"bytes":dataset.stat().st_size}}
    assert rec["command"][2:]==["--data",str(dataset),"--predictions","artifacts/autorec512-a3.f32","--input-drop",".5","--weight-decay","1e-5","--lr","2e-4"]
    assert ne.sha(src)==rec["predictions_artifact"]["sha256"]
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    y=ne.history("probex","ratings").astype(float)
    b=stable.stable_development(f,ref)
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl["folds"],ref["development"][ref["selected"]]["folds"],rtol=0,atol=1e-12)
    raw=np.fromfile(src,"<f4")[ret.map_rows()].astype(float)
    scores={}
    for name,other in (("direct",b),("family",anchor("known"))):
        delta=raw-other
        def weight(mask):
            x=delta[mask]
            return float(np.clip(x@(y-b)[mask]/(x@x+100),0,1))
        held=b.copy()
        for k in range(5):
            idx=f==k
            held[idx]+=weight(~idx)*delta[idx]
        scores[name]=dict(weight=weight(np.ones(len(f),bool)),metrics=blend.metrics(ne.clipped(held),y,f))
    eligible=[name for name,v in scores.items() if ret.qualifies(v["metrics"],ctrl)]
    best=min(eligible,key=lambda name:scores[name]["metrics"]["pooled"]) if eligible else "control"
    result=dict(selected=best,control=ctrl,arms=scores,known_source_sha256=ne.sha(src),parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",result)
    print("selected",best,flush=True)
    if best=="control":
        save(OUT/"freeze.json",result)
        return
    data,meta=validate_dataset("artifacts/qualifying/dataset/manifest.json")
    out=OUT/"raw.f32"
    cmd=[sys.executable,"scripts/autorec.py","--data",str(data),"--predictions",str(out),
         "--input-drop",".5","--weight-decay","1e-5","--lr","2e-4","--epochs","44","--unlabeled-final"]
    save(OUT/"refit.json",dict(command=cmd,script_sha256=ne.sha(Path(cmd[1])),data_sha256=meta["outputs"][data.name]))
    with (OUT/"training.log").open("w") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    p=Path(ref["qualifying_vector"])
    assert ne.sha(p)==ref["sha256"]
    qb=np.fromfile(p,"<f4").astype(float)
    qa=qb if best=="direct" else anchor("qual")
    z=np.fromfile(out,"<f4").astype(float)
    assert z.shape==qb.shape and np.isfinite(z).all()
    ne.clipped(qb+scores[best]["weight"]*(z-qa)).astype("<f4").tofile(OUT/"selected.f32")
    result["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",result)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
