"""Reconstruct both roles using independently aggregated residual sums."""
import importlib.util
from pathlib import Path
import numpy as np
from gbdt_blend import PROBE,load
import own_cohort_calibration as original
import own_neighbor_experiment as ne
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save


def replay(labels,anchor,groups,source_folds,rows,target_folds,base):
    result=base.copy()
    for fold in range(5):
        donor=np.flatnonzero(source_folds!=fold)
        selected=np.flatnonzero(target_folds==fold)
        ids=rows[selected]
        error=labels[donor]-anchor[donor]
        fitted=np.zeros(len(ids))
        for group,prior in groups:
            old=group[donor];new=group[ids]
            # Independent group-by using sorted labels and reduceat on each occupied group.
            def summarize(keys,values):
                ix=keys.argsort(kind="stable")
                unique,starts,counts=np.unique(keys[ix],return_index=True,return_counts=True)
                size=int(group.max())+1
                n=np.zeros(size);totals=np.zeros(size)
                n[unique]=counts;totals[unique]=np.add.reduceat(values[ix],starts)
                return n,totals
            nd,sd=summarize(old,error)
            nt,st=summarize(new,base[selected]-anchor[ids]+fitted)
            fitted+=((sd*nt-st*nd)/(nd*nt+prior*(nd+nt)).clip(1))[new]
        result[selected]=ne.clipped(base[selected]+.5*fitted.clip(-.1,.1))
    return result


def main():
    out=original.OUT
    frozen=stable.read(out/"freeze.json")
    ref=stable.read(stable.RECEIPT)["stable_subspace_diagnostic"]
    assert ne.sha(Path(ref["qualifying_vector"]))==ref["sha256"]==frozen["parent_sha256"]
    data=load(Path("data/processed/netflix.bin"));probe=data["probe"]
    ix=ret.map_rows()
    q=np.fromfile(ne.ROOT/"own-joint-cohort-source-20261126/zero-queries.bin",PROBE)
    assert not q["rating"].any()
    anchor=original.reference(len(probe)+len(q))
    u=np.concatenate([probe["user"],q["user"]])
    item=np.concatenate([probe["item"],q["item"]]).astype(int)
    day=np.concatenate([probe["day"],q["day"]]).astype(int)
    n=np.diff(data["train_offsets"])[u]
    counts=np.bincount(data["train_items"],minlength=data["items"]+1)
    group=[(5*np.searchsorted(np.arange(1.5,4.76,.25),anchor,side="right")+np.searchsorted([30,90,250,650],n,side="right"),1200),
           ((day//90)*5+np.searchsorted([300,1500,7000,30000],counts[item],side="right"),1200),(item-1,800)]
    raw_users=np.load(ne.ROOT/"qualifying/dataset/dense-to-raw-user.npy")
    ids=ne.history("fulltrain","uidx_to_uid")
    canon=np.searchsorted(ids,raw_users)
    np.testing.assert_array_equal(ids[canon],raw_users)
    folds=ne.user_folds(canon[u]);donor=folds[:len(probe)]
    np.testing.assert_array_equal(donor[ix],ne.user_folds(ne.history("probex","user_idxs")))
    np.testing.assert_array_equal(folds[len(probe):],ne.user_folds(ne.history("qual","user_idxs")))
    b=stable.stable_development(donor[ix],ref)
    known=replay(probe["rating"],anchor,group,donor,ix,donor[ix],b)
    stats=original.blend.metrics(known,probe["rating"][ix],donor[ix])
    np.testing.assert_allclose(stats["folds"],frozen["candidate"]["folds"],atol=1e-12,rtol=0)
    np.save(out/"known-selected.npy",known)
    base=np.fromfile(ref["qualifying_vector"],"<f4").astype(float)
    expected=np.fromfile(out/"selected.f32","<f4")
    assert ne.sha(out/"selected.f32")==frozen["qualifying_hashes"]["selected"]
    new=replay(probe["rating"],anchor,group,donor,np.arange(len(probe),len(u)),folds[len(probe):],base).astype("<f4")
    np.testing.assert_array_equal(new,expected)
    spec=importlib.util.spec_from_file_location("audit",ne.RANK/"evaluate.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    scores=mod.verify_audit(out,frozen["qualifying_hashes"])["selected"]
    receipt=dict(model="Own-trained cohort calibration",qualifying=scores,development=stats,protocol=stable.read(out/"protocol.json"),
                 parent_sha256=ref["sha256"],selected_sha256=ne.sha(out/"selected.f32"),qualifying_vector=str(out/"selected.f32"),
                 known_vector=str(out/"known-selected.npy"),known_sha256=ne.sha(out/"known-selected.npy"),
                 reconstructed_rows=len(new),different_float32_values=0,independent_scores_recomputed=True,
                 recipe_sha256=ne.sha(Path(original.__file__)),verifier_sha256=ne.sha(Path(__file__)))
    save(Path("experiments/OWN-cohort-calibration-20261127.json"),receipt)
    print("Verified",len(new),"qualifying forecasts; independently scored both groups.",flush=True)


if __name__=="__main__":
    main()
