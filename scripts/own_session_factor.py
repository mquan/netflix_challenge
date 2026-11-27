"""Run two independent full-rating factor fits, screen each and audit frozen promotions."""
import ctypes
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as retained
import own_supported_stack as baseline

OUT = Path("artifacts/own-session-factor-campaign-20261127")
ARMS = ("same-day", "ordinal-same-day")
EPOCHS = 48


def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def forecast(lib, phase, arm, folder):
    train="trainx" if phase=="probex" else "fulltrain"
    counts=ne.history(train,"user_cnts")
    offsets=np.r_[0,counts.cumsum()].astype("i")
    arrays=[offsets,*[ne.history(train,k) for k in ("item_idxs","dates","ratings")],
            *[ne.history(phase,k) for k in ("user_idxs","item_idxs","dates")]]
    assert [a.dtype.name for a in arrays]==["int32","int16","int16","int8","int32","int16","int16"]
    assert all(a.flags.c_contiguous for a in arrays)
    movies=len(ne.history(train,"item_cnts"))
    assert offsets[-1]==len(arrays[1])==len(arrays[2])==len(arrays[3])
    assert all(a.min()>=0 and a.max()<4096 for a in (arrays[2],arrays[6]))
    assert all(a.min()>=0 and a.max()<movies for a in (arrays[1],arrays[5]))
    assert arrays[4].min()>=0 and arrays[4].max()<len(counts)
    out=np.full(len(arrays[4]),np.nan,"f")
    lib.session_fit(len(counts),movies,len(out),EPOCHS,int(arm==ARMS[1]),
                    *[a.ctypes.data for a in (*arrays,out)])
    assert np.isfinite(out).all()
    np.save(folder/(phase+".npy"),out)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    source=Path(__file__).with_suffix(".cpp")
    save(OUT/"protocol.json",dict(arms=ARMS,rank=64,epochs=EPOCHS,
         input="Only local trainx or fulltrain stars. Query IDs and dates contribute implicit movie-set membership.",
         parent=baseline.read(baseline.RECEIPT)["stable_subspace_diagnostic"]["sha256"],
         gate="Single positive weight fitted on development users, pooled gain and four of five improved user folds. Fulltrain refit and independent audit for each admitted arm.",
         source_sha256=ne.sha(source)))
    binary=OUT/"session.dylib"
    subprocess.run(["c++","-O3","-std=c++17","-shared","-fPIC",str(source),"-o",str(binary)],check=True)
    lib=ctypes.CDLL(str(binary.resolve()))
    lib.session_fit.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*8
    lib.session_fit.restype=None
    report=baseline.read(baseline.RECEIPT)["stable_subspace_diagnostic"]
    parent=Path(report["qualifying_vector"])
    assert ne.sha(parent)==report["sha256"]
    y=ne.history("probex","ratings").astype(float)
    fold=ne.user_folds(ne.history("probex","user_idxs")).astype(int)
    b=baseline.stable_development(fold,report)
    ctrl=blend.metrics(b,y,fold)
    np.testing.assert_allclose(ctrl["folds"],report["development"][report["selected"]]["folds"],atol=1e-12,rtol=0)
    for arm in ARMS:
        folder=OUT/arm
        folder.mkdir(exist_ok=True)
        print("training",arm,flush=True)
        raw=forecast(lib,"probex",arm,folder)
        direction=raw.clip(1,5).astype(float)-b
        def weight(mask):
            x=direction[mask]
            return float(np.clip(x@(y-b)[mask]/(x@x+50),0,1))
        held=b.copy()
        for k in range(5):
            mask=fold==k
            held[mask]+=weight(~mask)*direction[mask]
        known=blend.metrics(held,y,fold)
        w=weight(np.ones(len(y),bool))
        good=retained.qualifies(known,ctrl)
        rec=dict(arm=arm,own_trained=True,selected="candidate" if good else "control",weight=w,
                 raw_probex_rmse=ne.rmse(raw.clip(1,5),y),control=ctrl,candidate=known,
                 parent_sha256=report["sha256"],probex_sha256=ne.sha(folder/"probex.npy"),qualifying_hashes={})
        save(folder/"selection.json",rec)
        if good:
            raw=forecast(lib,"qual",arm,folder)
            base=np.fromfile(parent,"<f4").astype(float)
            ((1-w)*base+w*raw.clip(1,5)).astype("<f4").tofile(folder/"selected.f32")
            rec["qualifying_hashes"]["selected"]=ne.sha(folder/"selected.f32")
        save(folder/"freeze.json",rec)
        if good:
            ne.audit(folder,ne.LABELS)
            spec=importlib.util.spec_from_file_location("independent",ne.RANK/"evaluate.py")
            verifier=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(verifier)
            verifier.verify_audit(folder,rec["qualifying_hashes"])
        print(arm,rec["selected"],known["pooled"]-ctrl["pooled"],flush=True)


if __name__=="__main__":
    main()
