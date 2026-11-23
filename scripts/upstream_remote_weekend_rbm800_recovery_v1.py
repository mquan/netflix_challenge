"""Read-only preflight for a separate full RBM800 archive recovery."""

from pathlib import Path

import upstream_remote_weekend_http1_download_v1 as http1
from upstream_remote_weekend_override_context import Context
import upstream_remote_weekend_override_runtime as runtime


JOB = 's3-rbm800p'
REVISION = '3df6003333f2496659c6cd0017c359384435dbbf'
OLD_QUEUE, OLD_REPORT, _ = runtime.paths(JOB)
RECOVERY = 'upstream-remote-weekend-rbm800-http1-recovery-v1'
QUEUE = runtime.ROOT / 'experiments' / RECOVERY
REPORT = QUEUE / 'return'
ARTIFACTS = runtime.ROOT / 'artifacts' / RECOVERY

TERMINAL_RECEIPTS = {
    OLD_QUEUE / 'first-scientific-baseline.json': '7d263a5d2adef73f50ff27f84fd897d03261212e1fdd84adbd67472b19388e8e',
    OLD_QUEUE / 'failure.json': 'db49eac8fb9c655e9c2bb786132dfe154595406da68f1042d359a159a9b44170',
    OLD_QUEUE / 'owner-release.json': '76d899d2bade8ae938eb6d4e0c41d09f5cfcd183c2e4eb636120cd0fa8752bb2',
    OLD_QUEUE / 'monitor.json': 'a7ec0cf566071c4524f4c99b16cfd235f0c738be2cdd67bc4e5ad51f091734c4',
    OLD_QUEUE / 'watch-ready.json': '6de4ef8d5536b7d10e3236a6e56451b4dc497f5132e354d317225c1ec4ca5eca',
    OLD_QUEUE / 'pinned-remote.json': '76d5a8ef0c342e72f147b25d418c059b8b69bc9a19176218e408aa5fa94bb584',
    OLD_QUEUE / 'transport-ownership.json': '7ff04c8d87e2940213488d74bb7649bc854c9690512c50900500f03ebfe1bb83',
    OLD_REPORT / 'downloads.log': '1a2116d11e4487316f27c1a666281059720ee9d1363e1ff89666c010aff31488',
}


def require_terminal_attempt():
    bindings = {str(path.relative_to(runtime.ROOT)): digest
                for path, digest in TERMINAL_RECEIPTS.items()}
    runtime.check_bindings(bindings)
    owner = runtime.read(OLD_QUEUE / 'monitor.json')
    watchdog = runtime.read(OLD_QUEUE / 'watch-ready.json')['watchdog']
    child = runtime.read(OLD_QUEUE / 'transport-ownership.json')
    if (runtime.identity.same_owner(owner, runtime.identity.process(owner['pid']))
            or runtime.identity.same_owner(watchdog, runtime.identity.process(watchdog['pid']))
            or runtime.same_child(child, runtime.identity.process(child['pid']))):
        raise ValueError('Previous RBM800 attempt still has a live owner, worker, or watchdog')
    return bindings


def prepare_context():
    """Return the unchanged full validator and pinned recovery evidence."""
    bindings = require_terminal_attempt()
    context = Context()
    context.transport.Download = http1.HTTP1Download
    spec = context.transport.job_spec(JOB)
    blobs = context.metadata(REVISION, JOB)
    index, _, _ = context.transport.validate_metadata(spec, blobs)
    runtime.ops.merge_bindings(bindings, context.bindings)
    protocol = runtime.check_protocol()
    runtime.ops.merge_bindings(bindings, protocol['source_sha256'])
    for source in (Path(__file__), Path(http1.__file__), runtime.PROTOCOL):
        runtime.ops.merge_bindings(bindings, {str(source.relative_to(runtime.ROOT)): runtime.ops.sha(source)})
    return context, spec, index, bindings


if __name__ == '__main__':
    context, spec, index, bindings = prepare_context()
    print(f'{JOB} verified metadata for {len(spec["published_columns"])} pairs, '
          f'{len(index["parts"])} archive parts and {len(bindings)} bound sources')
