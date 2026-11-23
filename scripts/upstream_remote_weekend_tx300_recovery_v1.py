"""Pin the separate full TX300 recovery to its original terminal attempt."""

from pathlib import Path

import upstream_remote_weekend_http1_download_v1 as http1
from upstream_remote_weekend_override_context import Context
import upstream_remote_weekend_override_runtime as runtime


JOB = 's3-tx300r'
REVISION = 'eb16e3ce04c169a87e8b115cf9fa85403ccb9218'
OLD_QUEUE, OLD_REPORT, _ = runtime.paths(JOB)
RECOVERY = 'upstream-remote-weekend-tx300-http1-recovery-v1'
QUEUE = runtime.ROOT / 'experiments' / RECOVERY
REPORT = QUEUE / 'return'
ARTIFACTS = runtime.ROOT / 'artifacts' / RECOVERY

TERMINAL_RECEIPTS = {
    OLD_QUEUE / 'first-scientific-baseline.json': 'fe53f6967b013506aece48a622d00d8140d2096adf90329dd3e809ca935dba4d',
    OLD_QUEUE / 'failure.json': 'a3d2c715051545da3f43177278512568a7c44dbb1173371322a1e6c11df9a2be',
    OLD_QUEUE / 'owner-release.json': '76d899d2bade8ae938eb6d4e0c41d09f5cfcd183c2e4eb636120cd0fa8752bb2',
    OLD_QUEUE / 'monitor.json': '565fe12fd1e04384bee6065fc25880279326af4405ab69ac7f5b61b9d5104b4a',
    OLD_QUEUE / 'watch-ready.json': 'c0178b47ef9e69ece766405d9392c75ab31da3314344e38d6795c35a836f706e',
    OLD_QUEUE / 'pinned-remote.json': '8ba9215c724654febaeb8a611ec696a35650a5e910bc51a4c2d70ee40af2f512',
    OLD_QUEUE / 'transport-ownership.json': '54dca14a504739b97328d93ec670adf5b1caf52bc8f45f5a910da83975637aa3',
    OLD_REPORT / 'downloads.log': '1a2116d11e4487316f27c1a666281059720ee9d1363e1ff89666c010aff31488',
}


def require_terminal_attempt():
    bindings = {str(path.relative_to(runtime.ROOT)): digest for path, digest in TERMINAL_RECEIPTS.items()}
    runtime.check_bindings(bindings)
    owner = runtime.read(OLD_QUEUE / 'monitor.json')
    watchdog = runtime.read(OLD_QUEUE / 'watch-ready.json')['watchdog']
    child = runtime.read(OLD_QUEUE / 'transport-ownership.json')
    if (runtime.identity.same_owner(owner, runtime.identity.process(owner['pid']))
            or runtime.identity.same_owner(watchdog, runtime.identity.process(watchdog['pid']))
            or runtime.same_child(child, runtime.identity.process(child['pid']))):
        raise ValueError('Original TX300 attempt still has a live owner, worker, or watchdog')
    return bindings


def prepare_context():
    bindings = require_terminal_attempt()
    context = Context()
    context.transport.Download = http1.HTTP1Download
    spec = context.transport.job_spec(JOB)
    index, _, _ = context.transport.validate_metadata(spec, context.metadata(REVISION, JOB))
    runtime.ops.merge_bindings(bindings, context.bindings)
    runtime.ops.merge_bindings(bindings, runtime.check_protocol()['source_sha256'])
    for source in (Path(__file__), Path(http1.__file__), runtime.PROTOCOL):
        runtime.ops.merge_bindings(bindings, {str(source.relative_to(runtime.ROOT)): runtime.ops.sha(source)})
    return context, spec, index, bindings


if __name__ == '__main__':
    _, spec, index, bindings = prepare_context()
    print(f'{JOB} verified metadata for {len(spec["published_columns"])} pairs, '
          f'{len(index["parts"])} archive parts and {len(bindings)} bound sources')
