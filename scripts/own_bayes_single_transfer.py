"""Compare individual Bayesian corrections and their combination on the ordinal-peer ensemble."""
from pathlib import Path
import numpy as np
import own_bayes_contrast as bayes
from own_session_transfer import PARENT, blend, joint, ne, ret, save, stable

RECEIPT = Path('experiments/OWN-bayes-single-transfer-screen-20261127.json')


def development_inputs(parent_path=PARENT):
    parent = stable.read(parent_path)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    src = stable.read(bayes.OUT/'selection.json')
    recipe = stable.read(Path('experiments/QUAL-B2-fixed128-recipe-20261116.json'))
    path = Path(recipe['column'])
    ix = ret.map_rows()
    anchor = joint.read_float(path, recipe['verified_files']['artifacts/retained-neural/'+path.name])[ix]
    directions = {}
    for name in ('B3', 'B4'):
        arm = src['arms'][name]
        directions[name] = joint.read_float(arm['source'], arm['source_sha256'])[ix].astype(float)-anchor
    y = ne.history('probex', 'ratings').astype(float)
    folds = ne.user_folds(ne.history('probex', 'user_idxs'))
    control = blend.metrics(base, y, folds)
    np.testing.assert_allclose(control['folds'], parent['development']['folds'], atol=1e-12, rtol=0)
    return parent, src, base, directions, y, folds, control


def main(export_arm=None, parent_path=PARENT, prefix="own-single"):
    screen_path = RECEIPT if prefix == "own-single" else Path("experiments") / (prefix + "-screen.json")
    parent, src, base, directions, y, folds, control = development_inputs(parent_path)
    arms = {}
    columns = np.column_stack(list(directions.values()))
    for name, x in [('B3', columns[:, :1]), ('B4', columns[:, 1:]),
                    ('mean', columns.mean(axis=1, keepdims=True)), ('separate', columns)]:
        held = base.copy()
        for k in range(5):
            mask = folds == k
            held[mask] += x[mask] @ joint.fit(x[~mask], (y-base)[~mask])
        score = blend.metrics(ne.clipped(held), y, folds)
        arms[name] = dict(score=score, weights=joint.fit(x, y-base).tolist(), admitted=bool(ret.qualifies(score,control)))
        if export_arm == name and arms[name]['admitted']:
            export(name, parent, ne.clipped(held), arms[name], screen_path, prefix)
    if export_arm:
        return
    save(screen_path, dict(parent_sha256=parent['selected_sha256'], control=control, arms=arms,
                       source_selection_sha256=ne.sha(bayes.OUT/'selection.json'),
                       separate_beats_mean=bool(ret.qualifies(arms['separate']['score'], arms['mean']['score']))))
    for name, arm in arms.items():
        print(name, arm['score']['pooled'], arm['admitted'], arm['weights'])


def export(name, parent, held, arm, screen_path, prefix):
    import importlib.util
    import own_bayes_average as average
    frozen = stable.read(screen_path)
    assert frozen['arms'][name] == arm and frozen['parent_sha256'] == parent['selected_sha256']
    root = average.OUT if name == 'B3' else bayes.OUT
    assert 'kept=144 sweep=160' in (root/'training.log').read_text().splitlines()[-1]
    refit = stable.read(root/'refit.json')
    cmd = refit['command']
    assert cmd[cmd.index('--seed')+1] == ('7' if name=='B3' else '13')
    assert ne.sha(cmd[0]) == refit['binary_sha256']
    assert ne.sha(cmd[cmd.index('--data')+1]) == refit['data_sha256']
    raw = np.fromfile(root/'model.f32', '<f4')
    q2 = joint.read_float(ret.OUT/'bayes/model.f32',stable.read(bayes.blend.OUT/'ablation-06/freeze.json')['qual_sources']['bayes']['sha256'])
    base = joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    assert base.shape == q2.shape == raw.shape and np.isfinite(raw).all()
    out = Path('artifacts')/(prefix+'-'+name.lower()+'-transfer-20261127')
    out.mkdir(exist_ok=True)
    path = out/'selected.f32'
    ne.clipped(base.astype(float)+arm['weights'][0]*(raw.astype(float)-q2)).astype('<f4').tofile(path)
    np.save(out/'known-selected.npy',held)
    hashes = dict(selected=ne.sha(path))
    rec = dict(model=name+' minus B2', development=arm['score'], weight=arm['weights'][0],
               parent_sha256=parent['selected_sha256'], source_sha256=ne.sha(root/'model.f32'),
               qualifying_hashes=hashes, selected_sha256=hashes['selected'], qualifying_vector=str(path),
               known_vector=str(out/'known-selected.npy'), known_sha256=ne.sha(out/'known-selected.npy'))
    save(out/'freeze.json',rec)
    ne.audit(out,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rec['qualifying']=mod.verify_audit(out,hashes)['selected']
    save(Path('experiments')/(prefix.replace('own-', 'OWN-', 1)+'-'+name.lower()+'-transfer-20261127.json'),rec)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', choices=['B3','B4'])
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--prefix', default='own-single')
    args = parser.parse_args()
    if args.parent != PARENT and args.prefix == 'own-single':
        parser.error('A new parent requires a distinct output prefix')
    main(args.export, args.parent, args.prefix)
