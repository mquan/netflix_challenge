"""Test temporal-neighborhood directions conditionally on the admitted Bayesian correction."""
from pathlib import Path
import numpy as np
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-bayes-neighborhood-20261127")
NAMES=("TN0-temporal-neighborhood-pilot","TN1-learned-decay-pilot","J2-joint128-reg02")


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(arms=["learned_decay_minus_fixed","learned_neighbors_minus_J2"],
                  admission="Learn each correction after fitting B4 on the same training users. Positive weight, ridge 100, cap one. Require lower pooled RMSE and at least four improving user folds. Choose lower pooled winner.",
                  bayesian_selection=ne.sha(bayes.OUT/"selection.json"))
    save(OUT/"protocol.json",protocol)
    ix=ret.map_rows()
    y=ne.history("probex","ratings").astype(float)
    f=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    b=stable.stable_development(f,ref)
    sel=stable.read(bayes.OUT/"selection.json")
    assert sel["selected"]=="B4" and ref["sha256"]==sel["parent_sha256"]
    s=sel["arms"]["B4"]
    p4=Path(s["source"]);assert ne.sha(p4)==s["source_sha256"]
    recipe=stable.read(Path("experiments/QUAL-B2-fixed128-recipe-20261116.json"))
    p2=Path(recipe["column"]);assert ne.sha(p2)==recipe["verified_files"]["artifacts/retained-neural/"+p2.name]
    d=np.fromfile(p4,"<f4")[ix].astype(float)-np.fromfile(p2,"<f4")[ix]
    raw=[];sources={}
    for name in NAMES:
        r=stable.read(Path("experiments",name+".json"))
        if name=="J2-joint128-reg02":
            manifest=stable.read(ne.ROOT/"own-joint-cohort-source-20261126/manifest.json")
            assert ne.sha(Path("data/processed/netflix.bin"))==manifest["training_data_sha256"]
            assert manifest["models"][name]["receipt_sha256"]==ne.sha(Path("experiments",name+".json"))
        for path,info in r.get("inputs",{}).items():
            assert ne.sha(Path(path))==info["sha256"]
        cmd=r["command"]
        assert cmd[1] in ("joint","temporal-neighborhood") and cmd[cmd.index("--data")+1]=="data/processed/netflix.bin"
        assert "--init-model" not in cmd
        src=r["predictions_artifact"];assert ne.sha(Path(src["path"]))==src["sha256"]
        raw.append(np.fromfile(src["path"],"<f4")[ix].astype(float))
        sources[name]=src
    assert stable.read(Path("experiments/G1-residual-neighbors64.json"))["command"][1:]==["graph","--data","data/processed/netflix.bin","--graph","artifacts/neighbors64.bin","--neighbors","64","--history-cap","256"]
    def coefficient(a,target):
        return float(np.clip(a@target/(a@a+100),0,1))
    def parent(train):
        return b+coefficient(d[train],(y-b)[train])*d
    masks=[f==k for k in range(5)]
    controls=[parent(~mask) for mask in masks]
    held=b.copy()
    for mask,p in zip(masks,controls):
        held[mask]=p[mask]
    ctrl=blend.metrics(ne.clipped(held),y,f)
    np.testing.assert_allclose(ctrl["folds"],s["known"]["folds"],rtol=0,atol=1e-12)
    full=parent(np.ones(len(y),bool))
    arms={}
    for name,z in zip(protocol["arms"],(raw[1]-raw[0],raw[1]-raw[2])):
        new=held.copy()
        for mask,p in zip(masks,controls):
            new[mask]+=coefficient(z[~mask],(y-p)[~mask])*z[mask]
        arms[name]=dict(candidate=blend.metrics(ne.clipped(new),y,f),weight=coefficient(z,y-full))
    good=[k for k,v in arms.items() if ret.qualifies(v["candidate"],ctrl)]
    selected=min(good,key=lambda a:arms[a]["candidate"]["pooled"]) if good else "control"
    save(OUT/"selection.json",dict(control=ctrl,arms=arms,selected=selected,sources=sources))
    print(selected,arms,flush=True)


if __name__=="__main__":
    main()
