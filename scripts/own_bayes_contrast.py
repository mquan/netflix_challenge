"""Screen locally trained rank-128 Bayesian forecasts conditional on the rank-64 forecast."""
import importlib.util
from pathlib import Path
import subprocess

import numpy as np
from gbdt_blend import load
from production_neural import validate_dataset
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-bayesian-contrast-20261127")
BANK=Path("../netflix_independent_ensemble/artifacts/independent-ensemble/bank/columns")
MODELS={"B3":("073","B3-full-r128"),"B4":("075","B4r-full-r128")}


def refit(out,best,recipe):
    assert best in MODELS
    binary=Path(recipe["binary"])
    assert ne.sha(binary)==recipe["verified_files"][str(binary.relative_to(binary.parents[3]))]
    data,metadata=validate_dataset("artifacts/qualifying/dataset/manifest.json")
    d=load(data)
    assert np.all(d["probe"]["rating"]==0) and len(d["probe"])==metadata["qualifying_count"]
    del d
    checkpoint=out/"model.bin"
    output=out/"model.f32"
    command=[str(binary),"bayes","--data",str(data),"--model",str(checkpoint),"--predictions",str(output),
             "--factors","128","--samples","160","--burn-in","16","--checkpoint-every","8",
             "--threads","4","--seed","7" if best=="B3" else "13"]
    if best=="B4":
        command.extend(["--item-bin","2","--drift","2"])
    save(out/"refit.json",dict(command=command,binary_sha256=ne.sha(binary),data_sha256=metadata["outputs"][data.name]))
    with (out/"training.log").open("a") as log:
        if checkpoint.exists():
            command.extend(["--init-model",str(checkpoint)])
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert ne.sha(data)==metadata["outputs"][data.name]
    return output


def main():
    OUT.mkdir(exist_ok=True)
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    save(OUT/"protocol.json",dict(arms=list(MODELS),reference="locally trained B2, rank 64",
         design="One nonnegative weight capped at one on B3-B2 or B4-B2. Lowest pooled RMSE with at least four improved user folds. Refit one 160-sweep model on known ratings for a frozen audit.",
         parent=ref["sha256"]))
    raw_data=ne.sha(Path("data/processed/netflix.bin"))
    ix=ret.map_rows()
    b2=Path(recipe["column"])
    assert ne.sha(b2)==recipe["verified_files"][str(b2.relative_to(b2.parents[2]))]
    reference=np.fromfile(b2,"<f4")[ix].astype(float)
    users=ne.history("probex","user_idxs")
    f=ne.user_folds(users).astype(int)
    y=ne.history("probex","ratings").astype(float)
    prior=stable.stable_development(f,ref)
    ctrl=blend.metrics(prior,y,f)
    np.testing.assert_allclose(ctrl["folds"],ref["development"][ref["selected"]]["folds"],rtol=0,atol=1e-12)
    results={}
    eligible=[]
    for name,(number,receipt) in MODELS.items():
        rec=stable.read(Path("experiments",receipt+".json"))
        src=BANK/(number+".f32")
        expected=rec["predictions_artifact"]["sha256"]
        assert rec["exit_code"]==0 and ne.sha(src)==expected
        assert rec["inputs"]["data/processed/netflix.bin"]["sha256"]==raw_data
        cmd=rec["command"]
        assert cmd[1]=="bayes" and cmd[cmd.index("--data")+1]=="data/processed/netflix.bin"
        if name=="B4":
            initial=stable.read(Path("experiments/B4-full-r128.json"))
            assert cmd[cmd.index("--init-model")+1]=="artifacts/bayes/B4-full-r128.sweep32.bin"
            assert initial["inputs"]=={"data/processed/netflix.bin":rec["inputs"]["data/processed/netflix.bin"]}
            assert initial["command"][1]=="bayes" and "--init-model" not in initial["command"]
        else:
            assert "--init-model" not in cmd and len(rec["inputs"])==1
        delta=np.fromfile(src,"<f4")[ix].astype(float)-reference
        def weight(mask):
            x=delta[mask]
            return float(np.clip(x@(y-prior)[mask]/(x@x+100),0,1))
        held=prior.copy()
        for k in range(5):
            idx=f==k
            held[idx]+=weight(~idx)*delta[idx]
        score=blend.metrics(ne.clipped(held),y,f)
        results[name]=dict(known=score,weight=weight(np.ones(len(f),bool)),source=str(src),source_sha256=expected)
        if ret.qualifies(score,ctrl):
            eligible.append(name)
    best=min(eligible,key=lambda a:results[a]["known"]["pooled"]) if eligible else "control"
    selection=dict(selected=best,control=ctrl,arms=results,parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",selection)
    print("selected",best,flush=True)
    if best=="control":
        save(OUT/"freeze.json",selection)
        return
    output=refit(OUT,best,recipe)
    p=Path(ref["qualifying_vector"])
    assert ne.sha(p)==ref["sha256"]
    q2=ret.OUT/"bayes/model.f32"
    recorded=stable.read(blend.OUT/"ablation-06/freeze.json")["qual_sources"]["bayes"]
    assert ne.sha(q2)==recorded["sha256"]
    base=np.fromfile(p,"<f4").astype(float)
    diff=np.fromfile(output,"<f4").astype(float)-np.fromfile(q2,"<f4")
    assert diff.shape==base.shape and np.isfinite(diff).all()
    ne.clipped(base+results[best]["weight"]*diff).astype("<f4").tofile(OUT/"selected.f32")
    selection["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",selection)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.verify_audit(OUT,selection["qualifying_hashes"])


if __name__=="__main__":
    main()
