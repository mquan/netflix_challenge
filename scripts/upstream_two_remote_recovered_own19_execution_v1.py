#!/usr/bin/env python3
"""Supervise the unchanged own19 audit using the complete recovered-archive ridge."""

import argparse
from pathlib import Path

from upstream_remote_weekend_override_context import isolated_module
import upstream_two_remote_recovered_execution_v1 as recovered


runtime, ROOT = recovered.runtime, recovered.ROOT
PROGRAM = Path(__file__).resolve()
REPORT = ROOT / 'experiments/upstream-two-remote-recovered-own19-execution-v1'
SCIENCE = ROOT / 'experiments/upstream-two-remote-recovered-own19-calibration-v1'
ARTIFACTS = ROOT / 'artifacts/upstream-two-remote-recovered-own19-calibration-v1'
COMPLETE = 'complete_owned_recovered_remote_own19_known_only_fit_and_independent_group_audit'
TEMPLATES = {
    'scripts/upstream_two_remote_own19_execution_v1.py': 'ee41575273901d2aeee987cf31c93e2b8fb6d73aa68d619a20c907daae257471',
    'scripts/upstream_two_remote_own19_study_v1.py': '1181dc6f9a95b788c1112687d3965405323c7a8d09a576b557b20f2a2cf64d67',
    'scripts/upstream_two_remote_own19_sources_v1.py': 'bc1f9b891692471fc144423f91f88aa9c82c8d28a96c336df4c742e4c11794b0',
}


def engine():
    runtime.check_bindings(TEMPLATES)
    owner = isolated_module('_recovered_own19_owner', ROOT / 'scripts/upstream_two_remote_own19_execution_v1.py')
    study = isolated_module('_recovered_own19_study', ROOT / 'scripts/upstream_two_remote_own19_study_v1.py')
    provider = isolated_module('_recovered_own19_provider', ROOT / 'scripts/upstream_two_remote_own19_sources_v1.py')
    upstream = recovered.engine()
    provider.remote_owner, provider.remote = upstream, upstream.study
    study.sources, study.REPORT, study.ART = provider, SCIENCE, ARTIFACTS
    owner.study, owner.provider, owner.upstream = study, provider, upstream
    owner.PROGRAM, owner.REPORT, owner.COMPLETE = PROGRAM, REPORT, COMPLETE
    declaration = owner.declaration

    def recovered_declaration():
        plan = declaration()
        runtime.ops.merge_bindings(plan['source_sha256'], TEMPLATES)
        return plan

    owner.declaration = recovered_declaration
    return owner


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--watch', action='store_true')
    modes.add_argument('--worker', choices=('known', 'freeze', 'preaudit', 'audit', 'canonical'))
    parser.add_argument('--lanes', nargs=2, type=int)
    args = parser.parse_args()
    owner = engine()
    if args.preflight:
        print(f"Recovered own19 declaration verified with {len(owner.declaration()['source_sha256'])} bound files")
    elif args.start:
        owner.start()
    elif not args.lanes:
        parser.error('Both original inherited lanes required')
    elif args.watch:
        owner.watch(args.lanes)
    else:
        owner.worker(args.worker, args.lanes)
