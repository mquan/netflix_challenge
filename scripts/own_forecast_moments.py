"""Calibrate conditional forecast means on common original-training predictors."""
from pathlib import Path
import importlib.util
import numpy as np
from gbdt_blend import load,PROBE
import own_neighbor_experiment as ne
import own_retained_history as ret
import own_overnight_blend as blend
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-forecast-moments-20261127")
PARENT=Path("experiments/OWN-cohort-calibration-20261127.json")


class Design:
    def __init__(self):
        joint=ne.ROOT/"own-joint-cohort-source-20261126"
        refs=stable.read(joint/"manifest.json")
        assert not refs["query_outcomes_read"]
        data_path=Path("data/processed/netflix.bin")
        assert ne.sha(data_path)==refs["training_data_sha256"]
        data=load(data_path)
        probe=data["probe"];q=np.fromfile(joint/"zero-queries.bin",PROBE)
        assert len(q)==2817131 and not q["rating"].any()
        self.n=len(probe)
        u=np.r_[probe["user"],q["user"]]
        item=np.r_[probe["item"],q["item"]].astype(int)
        self.day=(np.r_[probe["day"],q["day"]].astype("f")-1900)/850
        self.labels=probe["rating"].astype(float)
        self.activity=np.tanh((np.log1p(np.diff(data["train_offsets"])[u])-5)/1.5).astype("f")
        counts=np.bincount(data["train_items"],minlength=data["items"]+1)
        self.pop=np.tanh((np.log1p(counts[item])-8)/2).astype("f")
        mapping=np.load(ne.ROOT/"qualifying/dataset/dense-to-raw-user.npy")
        dense=ne.history("trainx","uidx_to_uid")
        canon=np.searchsorted(dense,mapping)
        np.testing.assert_array_equal(dense[canon],mapping)
        self.fold=ne.user_folds(canon[u])
        self.raw=[]
        extra=stable.read(ne.ROOT/"own-extra-joint-20261126/manifest.json")
        assert not extra["qualifying_labels_read"]
        for r in list(refs["models"].values())+list(extra["inputs"].values()):
            assert ne.sha(Path(r["vector"]))==r["vector_sha256"]
            self.raw.append(np.memmap(r["vector"],"<f4","r"))
        self.joint_count=len(self.raw)
        folder=ne.ROOT/"own-peer-replay-20261126"
        hist=stable.read(folder/"manifest.json")
        assert hist["query_self_excluded"] and not hist["qualifying_ratings_read"]
        assert ne.sha(folder/"effects.npy")==hist["output_sha256"]
        self.history=np.load(folder/"effects.npy",mmap_mode="r")
        self.raw.extend(self.history[:,j,0] for j in range(self.history.shape[1]))
        folder=ne.ROOT/"own-rbm-joint-20261126"
        rbms=stable.read(folder/"freeze.json")
        for path,digest in sorted(rbms["signals"].items()):
            assert ne.sha(Path(path))==digest
            self.raw.append(np.memmap(path,"<f4","r").reshape(-1,7)[:,0])
        assert all(len(v)==len(u) for v in self.raw)

    def block(self,rows):
        pred=np.column_stack([v[rows] for v in self.raw]).astype(float)
        count=self.joint_count
        joint=pred[:,:count].mean(1);hist=pred[:,count:count+3].mean(1)
        rbm=pred[:,count+3:].mean(1)
        anchor=.5*joint+.3*hist+.2*rbm
        z=(3*(pred-anchor[:,None])).clip(-3,3)
        u,p,d=self.activity[rows],self.pop[rows],self.day[rows]
        score=(anchor-3.5).clip(-2.5,1.5)
        # Shared-model disagreement identifies regions where the target blend weights differ.
        dis=np.column_stack((joint-hist,joint-rbm,hist-rbm))*3
        gate=np.column_stack((score,u,p,d))
        interactions=(dis[:,:,None]*gate[:,None,:]).reshape(len(rows),-1)
        x=np.column_stack((np.ones(len(rows)),score,score**2,score**3,u,p,d,u*p,d*u,d*p,
                           score*u,score*p,score*d,z,interactions,np.abs(dis),dis**2))
        return x,anchor


def moments(design,rows,target):
    by_fold=design.fold[rows]
    g=[];rhs=[];counts=[]
    for k in range(5):
        idx=np.flatnonzero(by_fold==k)
        gram=None;cross=None
        for start in range(0,len(idx),16384):
            selected=idx[start:start+16384]
            x,a=design.block(rows[selected])
            target_block=target[selected]-a
            if gram is None:
                gram=np.zeros((x.shape[1],x.shape[1]));cross=np.zeros(x.shape[1])
            gram+=x.T@x;cross+=x.T@target_block
        g.append(gram);rhs.append(cross);counts.append(len(idx))
    return np.array(g),np.array(rhs),np.array(counts)


def solve(g,r,n):
    penalty=np.full(len(r),.0025*n);penalty[0]=1.
    return np.linalg.solve(g+np.diag(penalty),r)


def corrected(design,rows,base,donor):
    dgram,drhs,dcount=donor
    qgram,qrhs,qcount=moments(design,rows,base)
    coef=[]
    for k in range(5):
        obs=solve(dgram.sum(0)-dgram[k],drhs.sum(0)-drhs[k],dcount.sum()-dcount[k])
        query=solve(qgram[k],qrhs[k],qcount[k])
        coef.append(obs-query)
    coef=np.array(coef)
    pred=base.copy()
    for start in range(0,len(rows),16384):
        sl=slice(start,start+16384);idx=rows[sl];x,_=design.block(idx)
        delta=np.einsum("ij,ij->i",x,coef[design.fold[idx].astype(int)])
        pred[sl]+=.35*delta.clip(-.18,.18)
    return ne.clipped(pred),coef


def main():
    OUT.mkdir(exist_ok=True)
    parent=stable.read(PARENT)
    save(OUT/"protocol.json",dict(parent_sha256=parent["selected_sha256"],
         design="For each user fold, fit ridge on original Probe star minus common anchor outside the fold. Fit the same ridge on target forecast minus anchor inside the fold using no target ratings. Predict with the difference in coefficients. Explanatory variables are frozen original-training forecasts, disagreements, score, date, activity and popularity.",
         ridge_per_row=.0025, dose=.35, maximum_update=.063,
         gate="Fixed candidate must lower pooled RMSE and four held-user folds. Freeze the qualifying vector before scoring."))
    d=Design();ix=ret.map_rows()
    f=d.fold[ix];np.testing.assert_array_equal(f,ne.user_folds(ne.history("probex","user_idxs")))
    assert ne.sha(Path(parent["known_vector"]))==parent["known_sha256"]
    b=np.load(parent["known_vector"])
    donor=moments(d,np.arange(d.n),d.labels)
    held,w=corrected(d,ix,b,donor)
    ctrl=blend.metrics(b,d.labels[ix],f);new=blend.metrics(held,d.labels[ix],f)
    np.testing.assert_allclose(ctrl["folds"],parent["development"]["folds"],rtol=0,atol=1e-12)
    ok=ret.qualifies(new,ctrl)
    result=dict(selected="candidate" if ok else "control",control=ctrl,candidate=new,
                parent_sha256=parent["selected_sha256"],qualifying_hashes={})
    save(OUT/"selection.json",result);print(result["selected"],new["pooled"]-ctrl["pooled"],flush=True)
    if ok:
        p=Path(parent["qualifying_vector"]);assert ne.sha(p)==parent["selected_sha256"]
        qb=np.fromfile(p,"<f4").astype(float)
        pred,qw=corrected(d,np.arange(d.n,len(d.fold)),qb,donor)
        np.savez(OUT/"fit.npz",development=w,qualifying=qw)
        np.save(OUT/"known-selected.npy",held)
        pred.astype("<f4").tofile(OUT/"selected.f32")
        result["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",result)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.verify_audit(OUT,result["qualifying_hashes"])


if __name__=="__main__":
    main()
