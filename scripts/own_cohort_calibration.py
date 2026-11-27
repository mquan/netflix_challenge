"""Estimate group calibration using original Probe labels and unlabeled target forecast means."""
import importlib.util
from pathlib import Path
import numpy as np
from gbdt_blend import load, PROBE
import own_anchor_context as ac
import own_bayes_rbm as rbm
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path("artifacts/own-cohort-calibration-20261127")


def reference(n):
    folder=ne.ROOT/"own-joint-cohort-source-20261126"
    receipt=stable.read(folder/"manifest.json")
    assert not receipt["query_outcomes_read"]
    v=np.zeros(n)
    for info in receipt["models"].values():
        p=Path(info["vector"])
        assert ne.sha(p)==info["vector_sha256"] and ne.sha(Path(info["training_receipt"]))==info["receipt_sha256"]
        v+=np.memmap(p,"<f4","r")*(.5/len(receipt["models"]))
    history=ne.ROOT/"own-peer-replay-20261126"
    rec=stable.read(history/"manifest.json")
    assert not rec["qualifying_ratings_read"] and rec["query_self_excluded"]
    assert ne.sha(history/"effects.npy")==rec["output_sha256"]
    h=np.load(history/"effects.npy",mmap_mode="r")
    v+=.3*h[:,:,0].mean(1,dtype=float)
    v+=.2*rbm.rbm_reference()
    return v


def adjustment(target,prior,anchor,labels,bins,donor_fold,query_fold):
    result=np.empty(len(prior))
    for k in range(5):
        donor=np.flatnonzero(donor_fold!=k)
        subset=np.flatnonzero(query_fold==k)
        ix=target[subset]
        observed_error=labels[donor]-anchor[donor]
        target_shift=prior[subset]-anchor[ix]
        correction=np.zeros(len(subset))
        for group,penalty in bins:
            # Remove the preceding adjustment from the remaining discrepancy in this target fold.
            ds=group[donor];ts=group[ix];size=int(group.max())+1
            nd=np.bincount(ds,minlength=size);nt=np.bincount(ts,minlength=size)
            donor_mean=np.bincount(ds,weights=observed_error,minlength=size)/nd.clip(1)
            target_mean=np.bincount(ts,weights=target_shift+correction,minlength=size)/nt.clip(1)
            eff=nd.astype(float)*nt/(nd+nt).clip(1)
            correction+=((donor_mean-target_mean)*eff/(eff+penalty))[ts]
        result[subset]=.5*correction.clip(-.1,.1)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/"protocol.json",dict(design="Estimate differences between donor mean observed star residuals and target mean ensemble-minus-anchor forecasts. Use 50% joint factors, 30% history networks, 20% native RBM as the same unupdated anchor for both roles.",
          order=["anchor score x activity (ridge 1200)","calendar quarter x movie popularity (ridge 1200)","individual movie (ridge 800)"],
          gate="One fixed half dose, cap 0.05 stars. Lower pooled RMSE and four better user folds. Original Probe donors always exclude target user's fold. Target group means use only unlabeled forecasts within the target fold."))
    folder=ne.ROOT/"own-joint-cohort-source-20261126"
    ds=Path("data/processed/netflix.bin")
    assert ne.sha(ds)==stable.read(folder/"manifest.json")["training_data_sha256"]
    data=load(ds)
    probe=data["probe"]
    q=np.fromfile(folder/"zero-queries.bin",PROBE)
    assert len(q)==2817131 and not q["rating"].any()
    orig_u=ac.old_probe()[0]
    ix=ret.map_rows()
    qfold=ne.user_folds(ne.history("qual","user_idxs"))
    donor=ne.user_folds(orig_u)
    f=ne.user_folds(ne.history("probex","user_idxs"))
    np.testing.assert_array_equal(donor[ix],f)
    u=np.r_[probe["user"],q["user"]]
    m=np.r_[probe["item"],q["item"]].astype(int)-1
    days=np.r_[probe["day"],q["day"]].astype(int)
    a=reference(len(u))
    count=np.diff(data["train_offsets"])[u]
    activity=np.digitize(count,[30,90,250,650])
    movies=np.bincount(data["train_items"],minlength=data["items"]+1)[1:]
    pop=np.digitize(movies[m],[300,1500,7000,30000])
    level=np.digitize(a,np.arange(1.5,4.76,.25))
    groups=[(level*5+activity,1200),((days//90)*5+pop,1200),(m,800)]
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    p=Path(ref["qualifying_vector"]);assert ne.sha(p)==ref["sha256"]
    b=stable.stable_development(f,ref)
    y=probe["rating"].astype(float)
    np.testing.assert_array_equal(y[ix],ne.history("probex","ratings"))
    delta=adjustment(ix,b,a,y,groups,donor,f)
    control=blend.metrics(b,y[ix],f)
    cand=blend.metrics(ne.clipped(b+delta),y[ix],f)
    ok=ret.qualifies(cand,control)
    rec=dict(selected="candidate" if ok else "control",control=control,candidate=cand,
             delta_rms=float(np.sqrt(np.mean(delta**2))),parent_sha256=ref["sha256"],qualifying_hashes={})
    save(OUT/"selection.json",rec)
    print(rec["selected"],cand["pooled"]-control["pooled"],flush=True)
    if ok:
        qb=np.fromfile(p,"<f4").astype(float)
        qdelta=adjustment(len(probe)+np.arange(len(q)),qb,a,y,groups,donor,qfold)
        ne.clipped(qb+qdelta).astype("<f4").tofile(OUT/"selected.f32")
        rec["qualifying_hashes"]["selected"]=ne.sha(OUT/"selected.f32")
    save(OUT/"freeze.json",rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec["qualifying_hashes"])


if __name__=="__main__":
    main()
