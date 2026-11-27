"""Replay admitted temporal neighbors on zero-label queries and combine with the frozen B4 run."""
import importlib.util
import subprocess
import time
from pathlib import Path
import numpy as np
import own_bayes_neighbors as study
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_supported_stack as stable
from own_session_factor import save


def main():
    out=study.OUT
    result=stable.read(out/"selection.json")
    name=result["selected"]
    if name=="control":
        return
    queries=ne.ROOT/"own-joint-cohort-source-20261126/zero-queries.bin"
    refs=stable.read(ne.ROOT/"own-joint-cohort-source-20261126/manifest.json")
    assert not refs["query_outcomes_read"]
    # Bind the sentinel projection to the canonical query addresses independently.
    from gbdt_blend import PROBE
    extra=np.fromfile(queries,PROBE)
    order=np.load(ne.ROOT/"qualifying/dataset/qualifying-order.npy",mmap_mode="r")
    mapping=np.load(ne.ROOT/"qualifying/dataset/dense-to-raw-user.npy",mmap_mode="r")
    assert len(extra)==len(order)==2817131 and not extra["rating"].any()
    np.testing.assert_array_equal(mapping[extra["user"]],order["raw_user"])
    for k in ("item","day"):
        np.testing.assert_array_equal(extra[k],order[k])
    subprocess.run(["make","build/netflix"],check=True)
    difference=None
    for sign,model in [(1,study.NAMES[1]),(-1,study.NAMES[0] if name=="learned_decay_minus_fixed" else study.NAMES[2])]:
        if model==study.NAMES[2]:
            info=refs["models"][model];array=Path(info["vector"])
            assert ne.sha(array)==info["vector_sha256"]
        else:
            r=stable.read(Path("experiments",model+".json"))
            cmd=r["command"]
            md=r["model_artifact"]
            assert ne.sha(Path(md["path"]))==md["sha256"]
            array=out/(model+".f32")
            subprocess.run(["build/netflix","eval-temporal-neighborhood","--data",cmd[cmd.index("--data")+1],
                            "--graph",cmd[cmd.index("--graph")+1],"--model",md["path"],"--append-unlabeled-queries",
                            str(queries),"--predictions",str(array)],check=True)
        raw=np.fromfile(array,"<f4")
        original=np.fromfile(result["sources"][model]["path"],"<f4")
        assert len(raw)==len(original)+len(extra) and np.isfinite(raw).all()
        np.testing.assert_allclose(raw[:len(original)],original,rtol=0,atol=2e-6)
        values=raw[len(original):].astype(float)
        difference=values if difference is None else difference+sign*values
    dose=result["arms"][name]["weight"]
    np.save(out/"qual-correction.npy",dose*difference)
    # B4 is an independent long refit. Its recovered scores never enter this recipe.
    freeze=bayes.OUT/"freeze.json"
    while not freeze.exists():
        time.sleep(60)
    b=stable.read(freeze);p=bayes.OUT/"selected.f32"
    assert b["selected"]=="B4" and ne.sha(p)==b["qualifying_hashes"]["selected"]
    path=out/"selected.f32"
    ne.clipped(np.fromfile(p,"<f4").astype(float)+dose*difference).astype("<f4").tofile(path)
    result.update(parent_sha256=ne.sha(p),qualifying_hashes={"selected":ne.sha(path)})
    save(out/"freeze.json",result)
    ne.audit(out,ne.LABELS)
    spec=importlib.util.spec_from_file_location("verify",ne.RANK/"evaluate.py")
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.verify_audit(out,result["qualifying_hashes"])


if __name__=="__main__":
    main()
