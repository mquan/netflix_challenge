"""Screen original large conditional RBMs alongside B4 and refit the selected chain."""
import importlib.util
from pathlib import Path
import re
import subprocess
import time
import numpy as np
import own_bayes_contrast as bayes
import own_overnight_blend as blend
import own_neighbor_experiment as ne
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save
from production_neural import validate_dataset
from gbdt_blend import load

OUT=Path("artifacts/own-bayes-rbm-20261127")
CHAINS={"P2":("057",["P2-rbm200-condbias-scratch"]),
        "P3C":("059",["P3-rbm200-seed7","P3C-rbm200-seed7-condbias"]),
        "P4C":("060",["P4-rbm300-wc001","P4C-rbm300-wc001-condbias"])}


def lineage(name, data_hash):
    num,names=CHAINS[name]
    prior=None
    stages=[]
    for stage in names:
        rec=stable.read(Path("experiments",stage+".json"))
        cmd=rec["command"]
        assert rec["exit_code"]==0 and cmd[1]=="rbm" and cmd[cmd.index("--data")+1]=="data/processed/netflix.bin"
        inputs=rec["inputs"]
        assert inputs["data/processed/netflix.bin"]["sha256"]==data_hash
        if prior:
            assert cmd[cmd.index("--init-model")+1]==prior["path"] and inputs[prior["path"]]["sha256"]==prior["sha256"] and len(inputs)==2
        else:
            assert "--init-model" not in cmd and len(inputs)==1
        log=Path("experiments",stage+".log")
        assert ne.sha(log)==rec["log_sha256"]
        curve=[(float(v),int(k)) for k,v in re.findall(r"epoch=(\d+) [^\n]*?probe_rmse=([\d.]+)",log.read_text())]
        steps=min(curve)[1]
        prior=rec["model_artifact"]
        stages.append((cmd,steps))
    src=bayes.BANK/(num+".f32")
    assert ne.sha(src)==rec["predictions_artifact"]["sha256"]
    return src,stages


def rbm_reference():
    folder=ne.ROOT/"own-rbm-joint-20261126"
    path=folder/"RBM-C7-visible-60e.f32"
    r=stable.read(folder/"freeze.json")
    assert ne.sha(path)==r["signals"][str(path)]
    # Column zero is the original-history native forecast on both query roles.
    return np.memmap(path,"<f4","r").reshape(-1,7)[:,0]


def main():
    OUT.mkdir(exist_ok=True)
    sel=stable.read(bayes.OUT/"selection.json")
    assert sel["selected"]=="B4"
    save(OUT/"protocol.json",dict(arms=list(CHAINS),reference="Original C7 RBM, hidden width 100, epoch 60.",
         design="Positive weight on each large RBM minus native C7, fitted after the B4 correction. Require a pooled improvement of 0.000010 and four better user folds. Refit lowest pooled winner using complete known ratings; fixed historical best epoch in each stage.",
         bayesian_selection=ne.sha(bayes.OUT/"selection.json")))
    data_hash=ne.sha(Path("data/processed/netflix.bin"))
    ix=ret.map_rows()
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    y=ne.history("probex","ratings").astype(float)
    b=stable.stable_development(f,ref)
    s=sel["arms"]["B4"]
    p4=Path(s["source"]);assert ne.sha(p4)==s["source_sha256"]
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    p2=Path(recipe["column"]);assert ne.sha(p2)==recipe["verified_files"]["artifacts/retained-neural/"+p2.name]
    d=np.fromfile(p4,"<f4")[ix].astype(float)-np.fromfile(p2,"<f4")[ix]
    def coefficient(x,e):
        return float(np.clip(x@e/(x@x+100),0,1))
    masks=[f==k for k in range(5)]
    parents=[b+coefficient(d[~m],(y-b)[~m])*d for m in masks]
    held=b.copy()
    for m,p in zip(masks,parents):
        held[m]=p[m]
    ctrl=blend.metrics(ne.clipped(held),y,f)
    np.testing.assert_allclose(ctrl["folds"],s["known"]["folds"],rtol=0,atol=1e-12)
    full=b+s["weight"]*d
    native=rbm_reference()
    arms={};recipes={}
    for name in CHAINS:
        src,stages=lineage(name,data_hash)
        recipes[name]=stages
        delta=np.fromfile(src,"<f4")[ix].astype(float)-native[ix]
        new=held.copy()
        for m,p in zip(masks,parents):
            new[m]+=coefficient(delta[~m],(y-p)[~m])*delta[m]
        arms[name]=dict(candidate=blend.metrics(ne.clipped(new),y,f),weight=coefficient(delta,y-full),
                        stages=stages,original_sha256=ne.sha(src))
    good=[k for k,v in arms.items() if ret.qualifies(v["candidate"],ctrl) and v["candidate"]["pooled"]<ctrl["pooled"]-.000010]
    best=min(good,key=lambda k:arms[k]["candidate"]["pooled"]) if good else "control"
    result=dict(control=ctrl,selected=best,arms=arms,qualifying_hashes={})
    save(OUT/"selection.json",result)
    print("selected",best,flush=True)
    if best=="control":
        save(OUT/"freeze.json",result)
        return
    data,meta=validate_dataset("artifacts/qualifying/dataset/manifest.json")
    ds=load(data)
    assert not ds["probe"]["rating"].any() and len(ds["probe"])==meta["qualifying_count"]
    del ds
    binary=OUT/"fixed-rbm"
    subprocess.run(["c++","-O3","-DNDEBUG","-std=c++17","-Wno-deprecated-declarations","scripts/own_fixed_rbm.cpp",
                    "-framework","Accelerate","-o",str(binary)],check=True)
    previous=None
    for j,(original,epochs) in enumerate(recipes[best]):
        cmd=list(original)
        cmd[0]=str(binary)
        model=OUT/(str(j)+".bin")
        pred=OUT/(str(j)+".f32")
        for flag,value in (("--data",data),("--model",model),("--predictions",pred),("--iterations",epochs)):
            cmd[cmd.index(flag)+1]=str(value)
        if previous:
            cmd[cmd.index("--init-model")+1]=str(previous)
        cmd+=["--fixed-epoch","--wait-for-checkpoint-space"]
        save(OUT/("stage-"+str(j)+".json"),dict(command=cmd,data_sha256=meta["outputs"][data.name],binary_sha256=ne.sha(Path(cmd[0]))))
        with (OUT/("stage-"+str(j)+".log")).open("w") as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        previous=model
    diff=np.fromfile(pred,"<f4").astype(float)-native[1408395:]
    assert len(diff)==2817131 and np.isfinite(diff).all()
    correction=arms[best]["weight"]*diff
    np.save(OUT/"correction.npy",correction)
    while not (bayes.OUT/"freeze.json").exists():
        time.sleep(60)
    root=bayes.OUT/"selected.f32"
    assert ne.sha(root)==stable.read(bayes.OUT/"freeze.json")["qualifying_hashes"]["selected"]
    outfile=OUT/"selected.f32"
    ne.clipped(np.fromfile(root,"<f4").astype(float)+correction).astype("<f4").tofile(outfile)
    result.update(parent_sha256=ne.sha(root),qualifying_hashes={"selected":ne.sha(outfile)})
    save(OUT/"freeze.json",result)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
