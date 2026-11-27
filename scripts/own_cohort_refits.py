"""Freeze successive fits for admitted original-model corrections on the calibrated ensemble."""
import argparse
import importlib.util
from pathlib import Path
import time

import numpy as np
from scipy.optimize import lsq_linear
import own_bayes_average as average
import own_bayes_contrast as bayes
import own_bayes_rbm as rbm
import own_k1_neighborhood as knn
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-cohort-refits-20261127")
PARENT=Path("experiments/OWN-cohort-calibration-20261127.json")
K1="K1-joint256-reg02-d97-mt"


def inputs():
    return dict(knn=stable.read(knn.OUT/"selection.json"),avg=stable.read(average.OUT/"selection.json"),
                bayes=stable.read(bayes.OUT/"selection.json"),rbm=stable.read(rbm.OUT/"selection.json"),
                k1=stable.read(ne.ROOT/"own-joint-cohort-source-20261126/manifest.json")["models"][K1])


def read_float(path,expected):
    path=Path(path)
    assert ne.sha(path)==expected
    return np.memmap(path,"<f4","r")


def development(src,ix):
    original=read_float(bayes.BANK/"068.f32",src["knn"]["source_sha256"])
    k1=read_float(src["k1"]["vector"],src["k1"]["vector_sha256"])
    n=len(original)
    assert len(k1)==n+2817131
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    p=Path(recipe["column"])
    b2=read_float(p,recipe["verified_files"]["artifacts/retained-neural/"+p.name])
    def direction(name):
        r=src["bayes"]["arms"][name]
        return read_float(r["source"],r["source_sha256"])[ix].astype(float)-b2[ix]
    name=src["rbm"]["selected"]
    raw=read_float(bayes.BANK/(rbm.CHAINS[name][0]+".f32"),src["rbm"]["arms"][name]["original_sha256"])
    return dict(knn=original[ix].astype(float)-k1[ix],bayes=.5*(direction("B3")+direction("B4")),
                rbm=raw[ix].astype(float)-rbm.rbm_reference()[ix])


def fit(x,y):
    g=x.T@x+100*np.eye(x.shape[1])
    factor=np.linalg.cholesky(g)
    result=lsq_linear(factor.T,np.linalg.solve(factor,x.T@y),bounds=(0,1),tol=1e-12)
    assert result.success
    return result.x


def await_freeze(folder):
    path=folder/"freeze.json"
    while not path.exists():
        time.sleep(60)
    rec=stable.read(path)
    return read_float(folder/"selected.f32",rec["qualifying_hashes"]["selected"])


def qualifying(names,src):
    columns={}
    original=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    stable_base=read_float(original["qualifying_vector"],original["sha256"]).astype(float)
    if "knn" in names:
        selected=await_freeze(knn.OUT)
        raw=np.memmap(knn.OUT/"combined.f32","<f4","r")
        base=read_float(src["k1"]["vector"],src["k1"]["vector_sha256"])
        columns["knn"]=raw[1408395:].astype(float)-base[1408395:]
        np.testing.assert_array_equal(ne.clipped(stable_base+src["knn"]["weight"]*columns["knn"]).astype("<f4"),selected)
    if "bayes" in names:
        selected=await_freeze(average.OUT)
        b2info=stable.read(blend.OUT/"ablation-06/freeze.json")["qual_sources"]["bayes"]
        b2=read_float(b2info["path"],b2info["sha256"])
        b3=np.fromfile(average.OUT/"model.f32","<f4").astype(float)-b2
        b4=np.fromfile(bayes.OUT/"model.f32","<f4").astype(float)-b2
        columns["bayes"]=(b3+b4)*.5
        np.testing.assert_array_equal(ne.clipped(stable_base+src["avg"]["weight"]*columns["bayes"]).astype("<f4"),selected)
    if "rbm" in names:
        selected=await_freeze(rbm.OUT)
        name=src["rbm"]["selected"]
        index=len(src["rbm"]["arms"][name]["stages"])-1
        raw=np.fromfile(rbm.OUT/(str(index)+".f32"),"<f4")
        columns["rbm"]=raw.astype(float)-rbm.rbm_reference()[1408395:]
        b4_selected=await_freeze(bayes.OUT)
        expected=ne.clipped(b4_selected.astype(float)+src["rbm"]["arms"][name]["weight"]*columns["rbm"])
        np.testing.assert_array_equal(expected.astype("<f4"),selected)
    return np.column_stack([columns[n] for n in names])


def main(parent_path=PARENT, output=OUT):
    output.mkdir(exist_ok=True)
    stages=[("neighbors",["knn"]),("joint",["bayes","rbm"])]
    save(output/"protocol.json",dict(parent_receipt_sha256=ne.sha(parent_path),stages=stages,
         fit="Fit bounded nonnegative ridge weights on deltas from original own-model pairs, penalty 100. Start each fit from the calibrated parent. The joint stage includes K1 if admitted at stage one.",
         selection="Require lower pooled RMSE and four improving user folds relative to last accepted stage. All weights and decisions fixed before processing qualifying refits."))
    parent=stable.read(parent_path);src=inputs()
    assert src["knn"]["selected"]==src["avg"]["selected"]=="candidate"
    assert src["bayes"]["selected"]=="B4" and src["rbm"]["selected"]=="P4C"
    path=Path(parent["known_vector"]);assert ne.sha(path)==parent["known_sha256"]
    b=np.load(path)
    ix=ret.map_rows();d=development(src,ix)
    y=ne.history("probex","ratings").astype(float)
    f=ne.user_folds(ne.history("probex","user_idxs"))
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl["folds"],parent["development"]["folds"],rtol=0,atol=1e-12)
    accepted=[];promoted=[]
    for stage,extra in stages:
        folder=output/stage;folder.mkdir(exist_ok=True)
        names=accepted+extra
        x=np.column_stack([d[n] for n in names])
        held=b.copy()
        for k in range(5):
            val=f==k
            held[val]+=x[val]@fit(x[~val],(y-b)[~val])
        held=ne.clipped(held)
        cand=blend.metrics(held,y,f);ok=ret.qualifies(cand,ctrl)
        w=fit(x,y-b)
        rec=dict(selected="candidate" if ok else "control",columns=names,weights=w.tolist(),
                 control=ctrl,candidate=cand,parent_sha256=parent["selected_sha256"],qualifying_hashes={})
        save(folder/"selection.json",rec)
        print(stage,rec["selected"],cand["pooled"],flush=True)
        if ok:
            np.save(folder/"known-selected.npy",held)
            rec["known_sha256"]=ne.sha(folder/"known-selected.npy")
            promoted.append((folder,rec))
            accepted=names;ctrl=cand
    save(output/"development.json",dict(promoted=[p.name for p,_ in promoted],selected_columns=accepted))
    qb=read_float(parent["qualifying_vector"],parent["selected_sha256"]).astype(float)
    for folder,rec in promoted:
        x=qualifying(rec["columns"],src)
        out=folder/"selected.f32"
        ne.clipped(qb+x@rec["weights"]).astype("<f4").tofile(out)
        rec["qualifying_hashes"]["selected"]=ne.sha(out)
        save(folder/"freeze.json",rec)
        ne.audit(folder,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
        v.verify_audit(folder,rec["qualifying_hashes"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,default=PARENT)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    main(args.parent,args.output)
