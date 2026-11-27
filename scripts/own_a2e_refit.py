"""Train the selected 768-token masked sequence model and score its frozen ensemble."""
import dataclasses
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from production_neural import digest, find_recipe, load_trainer, validate_dataset

OUT = Path('artifacts/own-masked-family-20261127')
PRODUCER = OUT/'A2e'
REGISTRY = OUT/'registry.json'
PARENT = Path('experiments/OWN-forecast-moments-20261127.json')
DATA = Path('artifacts/qualifying/dataset/manifest.json')


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def train(prepare_only=False):
    selection = read(OUT/'selection.json')
    assert selection['selected'] == 'A2e'
    registry = read(Path('experiments/QUAL-A2h-registry.json'))
    base = registry['recipes'][0]
    source = Path('../netflix_independent_ensemble/artifacts/independent-ensemble/bank/columns/076.f32')
    assert digest(source) == selection['arms']['A2e']['column_sha256']
    receipt = Path('experiments/A2e-refit.json')
    historical = read(receipt)
    cmd = historical['command']
    assert cmd[cmd.index('--seq-len')+1] == '768' and cmd[cmd.index('--suffix-prob')+1] == '0'
    template = base['command_template'].copy()
    template[template.index('--seq-len')+1] = '768'
    recipe = dict(column=str(source), column_sha256=digest(source), command_template=template,
                  fixed_epochs=12, sources=base['sources'], historical_receipt_sha256=digest(receipt),
                  execution_note='768-token A2e architecture with the archived A2h implementation. Use a 16384-token training batch and pad rows to four for local GPU memory.')
    registry['recipes'] = [recipe]
    save(REGISTRY,registry)
    subprocess.run([sys.executable,'scripts/production_neural.py','--column',source.name,
                    '--dataset-manifest',str(DATA),'--output-dir',str(OUT/'prepared' if prepare_only else PRODUCER),'--registry',str(REGISTRY),
                    '--archive','experiments/QUAL-neural-sources.zip',*(() if prepare_only else ('--train',)), '--training-only',
                    '--pad-rows','4','--journal-optimizer'],check=True)


def export():
    import numpy as np
    report = read(PRODUCER/'report.json')
    assert report['state'] == 'trained' and report['fixed_epochs'] == 12
    registry = read(REGISTRY)
    recipe = find_recipe(registry,Path(report['column']).name)
    trainer = load_trainer(recipe,PRODUCER/'source')
    data, metadata = validate_dataset(DATA)
    assert digest(DATA) == report['dataset_manifest_sha256'] and metadata['outputs'][data.name] == report['data_sha256']
    d = trainer.load(data)
    assert len(d['probe']) == 2817131 and not d['probe']['rating'].any()
    checkpoint = PRODUCER/'model.pt'
    assert digest(checkpoint) == report['checkpoint_sha256']
    saved = trainer.torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['epoch'] == 12 and saved['config'] == report['config']
    c = dataclasses.replace(trainer.Config(**saved['config']),device='cpu',batch_tokens=8192)
    trainer.torch.set_num_threads(2)
    model = trainer.SequenceModel(saved['items'],c,saved['weeks'])
    model.load_state_dict(saved['state'])
    pred = trainer.predict(model,d)
    assert pred.shape == (2817131,) and np.isfinite(pred).all()
    pred.astype('<f4').tofile(PRODUCER/'model.f32')


def audit():
    import numpy as np
    import own_neighbor_experiment as ne
    selection = read(OUT/'selection.json')
    arm = selection['arms']['A2e']
    parent = read(PARENT)
    assert selection['parent_sha256'] == parent['selected_sha256']
    ref = Path('artifacts/qualifying')/arm['reference']
    info = read(ref/'report.json')
    assert info['state'] == 'complete' and info['dataset_manifest_sha256'] == digest(DATA)
    assert digest(ref/'model.f32') == info['predictions_sha256']
    p = Path(parent['qualifying_vector'])
    assert digest(p) == parent['selected_sha256']
    raw = np.fromfile(PRODUCER/'model.f32','<f4').astype(float)
    delta = raw - np.fromfile(ref/'model.f32','<f4')
    pred = ne.clipped(np.fromfile(p,'<f4').astype(float) + arm['weight']*delta)
    out = OUT/'selected.f32'
    pred.astype('<f4').tofile(out)
    hashes = {'selected':digest(out)}
    save(OUT/'freeze.json',dict(selection=selection, model_sha256=digest(PRODUCER/'model.f32'), qualifying_hashes=hashes))
    ne.audit(OUT,ne.LABELS)
    spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.verify_audit(OUT,hashes)


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'export':
        export()
    elif sys.argv[1:] == ['prepare']:
        train(prepare_only=True)
    else:
        train()
        subprocess.run([sys.executable,__file__,'export'],check=True)
        audit()
