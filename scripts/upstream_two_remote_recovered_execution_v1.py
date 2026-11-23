#!/usr/bin/env python3
"""Run the unchanged remote ridge study on both independently verified recoveries."""

import argparse
from pathlib import Path

from upstream_remote_weekend_override_context import isolated_module
import upstream_two_remote_recovered_sources_v1 as incoming


runtime, ROOT = incoming.runtime, incoming.ROOT
PROGRAM = Path(__file__).resolve()
NAME = 'upstream-two-remote-recovered-trajectories-ridge-v1'
REPORT = ROOT / 'experiments/upstream-two-remote-recovered-trajectories-execution-v1'
SCIENCE = ROOT / 'experiments' / NAME
ARTIFACTS = ROOT / 'artifacts' / NAME
COMPLETE = 'complete_owned_two_recovered_remote_trajectories_full_ridge_pair_and_independent_replay'
TEMPLATES = {
    'scripts/upstream_two_remote_trajectories_execution_v1.py': '7cb6f21f25313f1df84606b3134090071d61441499f8e1ce135f4fd86a2864eb',
    'scripts/upstream_two_remote_trajectories_study_v1.py': '03fcadf50e5f5eada38f6846f38228f6d81720d99151966e2c5353316f38cf5f',
    'scripts/upstream_two_remote_trajectories_sources_v1.py': '9113f0aad810fea01b882aef2872b9785a40d86892a14e121e7faf6fa51986f1',
}


def prerequisites():
    return {name: digest for name, digest in incoming.attestations().items()
            if name.startswith(('experiments/', 'scripts/')) and not name.endswith(('.npy', '.npz', '.f32'))}


def engine():
    """Configure private module instances so both already-started owners are preserved."""
    runtime.check_bindings(TEMPLATES)
    execution = isolated_module('_recovered_two_remote_ridge_execution',
                                ROOT / 'scripts/upstream_two_remote_trajectories_execution_v1.py')
    study = isolated_module('_recovered_two_remote_ridge_study',
                            ROOT / 'scripts/upstream_two_remote_trajectories_study_v1.py')
    study.incoming = incoming
    study.NAME, study.REPORT, study.ARTIFACTS = NAME, SCIENCE, ARTIFACTS
    study.FIT, study.FREEZE, study.PROOF = (SCIENCE / name for name in
                                          ('known.json', 'frozen.json', 'independent-verification.json'))
    study.WEIGHTS, study.KNOWN, study.QUAL = (ARTIFACTS / name for name in
                                            ('weights.npy', 'known.f32', 'qualifying.f32'))
    execution.study = study
    execution.REPORT, execution.PROGRAM, execution.COMPLETE = REPORT, PROGRAM, COMPLETE
    execution.PHASES = {'known': (study.FIT, study.FIT_STATE), 'freeze': (study.FREEZE, study.FREEZE_STATE),
                        'independent': (study.PROOF, study.PROOF_STATE)}
    execution.prerequisites = prerequisites
    declaration = execution.declaration

    def recovered_declaration():
        plan = declaration()
        runtime.ops.merge_bindings(plan['source_sha256'], TEMPLATES)
        runtime.ops.merge_bindings(plan['source_sha256'], execution.bind(
            incoming.tx.__file__, incoming.tx_owner.__file__, incoming.recovery.__file__))
        return plan

    execution.declaration = recovered_declaration
    return execution


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--watch', action='store_true')
    modes.add_argument('--worker', choices=('known', 'freeze', 'independent'))
    parser.add_argument('--lanes', nargs=2, type=int)
    args = parser.parse_args()
    run = engine()
    if args.preflight:
        print(f"Recovered-trajectory declaration verified with {len(run.declaration()['source_sha256'])} bound files")
    elif args.start:
        run.start()
    elif not args.lanes:
        parser.error('Both inherited lane descriptions required')
    elif args.watch:
        run.watchdog(args.lanes)
    else:
        run.science(args.worker, args.lanes)
