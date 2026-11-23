#!/usr/bin/env python3
"""Supervise a separately owned full TX300 recovery on the original primary lane."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from upstream_remote_weekend_override_context import isolated_module
import upstream_remote_weekend_tx300_recovery_v1 as recovery


runtime = recovery.runtime
ROOT = runtime.ROOT
PROGRAM = Path(__file__).resolve()
ENGINE = ROOT / 'scripts/upstream_remote_weekend_rbm800_recovery_owner_v1.py'
ENGINE_SHA = 'e64505d3a234f189159fa22f58a1e2dfb043055fc961ead22307647ae3ce6cc6'
QUEUE, REPORT, ARTIFACTS = recovery.QUEUE, recovery.REPORT, recovery.ARTIFACTS
COMPLETE = 'complete_recovery_full_original_TX300_archive_and_independent_admission'


def engine_for_tx():
    """Use an isolated, source-verified copy of the shared recovery mechanics."""
    if runtime.ops.sha(ENGINE) != ENGINE_SHA:
        raise ValueError('Reviewed original archive recovery mechanics changed')
    engine = isolated_module('_tx300_full_archive_recovery_engine', ENGINE)
    engine.recovery = recovery
    engine.PROGRAM = PROGRAM
    engine.QUEUE, engine.REPORT, engine.ARTIFACTS = QUEUE, REPORT, ARTIFACTS
    engine.BASELINE = recovery.OLD_QUEUE / 'first-scientific-baseline.json'
    original = engine.declaration

    def declaration():
        plan = original()
        runtime.ops.merge_bindings(plan['source_sha256'], {str(ENGINE.relative_to(ROOT)): ENGINE_SHA})
        return plan

    engine.declaration = declaration
    return engine


def save(name, value):
    runtime.write(QUEUE / name, value, exclusive=True)


def finish(engine, limits, plan, proof_path, predecessor):
    completed = runtime.read(proof_path)
    _, spec, _, _ = recovery.prepare_context()
    if (completed['state'] != 'complete_independent_weekend_full_source_queries_projection_disjointness_and_all_compact_bits'
            or completed['job'] != recovery.JOB or completed['remote_commit'] != recovery.REVISION
            or completed['all_pairs'] != spec['published_columns']
            or completed['full_native_training_and_factor_payloads_stream_verified'] is not True
            or completed['qualifying_labels_read'] is not False
            or completed['numerical_public_features_read'] is not False or completed['score_claimed'] is not False):
        raise ValueError('Complete independently verified original TX300 return required')
    limits.check()
    bindings = dict(plan['source_sha256'])
    runtime.ops.merge_bindings(bindings, completed['source_sha256'])
    runtime.ops.merge_bindings(bindings, predecessor)
    engine.bind(bindings, QUEUE / 'plan.json', *(QUEUE / (p + '-completion.json') for p in runtime.PHASES))
    save('completion.json', dict(state=COMPLETE, job=recovery.JOB, remote_commit=recovery.REVISION,
                                 source_sha256=bindings, all_pairs=completed['all_pairs'],
                                 qualifying_labels_read=False, original_remote_resource_guarantees=False,
                                 qualifying_scores_claimed=False, automatically_retried=False,
                                 observed=runtime.stamp()))
    engine.status('complete')
    save('owner-release.json', dict(state='all_recovery_workers_terminal'))


def start(engine):
    plan = engine.declaration()
    if any(path.exists() for path in (QUEUE, REPORT, ARTIFACTS)):
        raise ValueError('Existing TX300 recovery evidence must be retained')
    runtime.durable_directory(QUEUE)
    owner = runtime.identity.process(os.getpid())
    save('plan.json', plan)
    save('owner.json', owner)
    try:
        with engine.LANE.open('a') as lane:
            with (QUEUE / 'watchdog.log').open('x') as log:
                fd = lane.fileno()
                watch_process = subprocess.Popen([sys.executable, '-u', str(PROGRAM), '--watch', '--lane-fd', str(fd)],
                                                 pass_fds=(fd,), cwd=ROOT, start_new_session=True,
                                                 stdout=log, stderr=subprocess.STDOUT)
            ready = QUEUE / 'watchdog-ready.json'
            while not ready.exists():
                if watch_process.poll() is not None:
                    raise RuntimeError('TX300 recovery watchdog exited before registration')
                time.sleep(.1)
            watchdog = runtime.read(ready)
            if not runtime.identity.same_owner(watchdog, runtime.identity.process(watch_process.pid)):
                raise RuntimeError('Exact TX300 watchdog registration required')
            limits = engine.Limits(plan, owner, watchdog)
            engine.await_local_priority(limits)
            while True:
                limits.check()
                try:
                    fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    engine.status('waiting_original_primary_lane')
                    time.sleep(10)
            predecessor = {}
            for phase in runtime.PHASES:
                worker = engine.run_phase(phase, fd, limits, predecessor)
                proof_path = REPORT / engine.PHASE_RESULT[phase]
                predecessor = {}
                engine.bind(predecessor, proof_path)
                save(phase + '-completion.json', dict(worker=worker, source_sha256=predecessor, observed=runtime.stamp()))
            finish(engine, limits, plan, proof_path, predecessor)
    except BaseException as error:
        runtime.best_effort(QUEUE / 'failure.json', dict(error=repr(error), job=recovery.JOB,
                                                         no_automatic_retry=True, observed=runtime.stamp()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--watch', action='store_true')
    modes.add_argument('--worker', choices=runtime.PHASES)
    parser.add_argument('--lane-fd', type=int)
    parser.add_argument('--gate-fd', type=int)
    args = parser.parse_args()
    engine = engine_for_tx()
    if args.preflight:
        plan = engine.declaration()
        print(f"TX300 recovery declaration verified with {len(plan['source_sha256'])} bound files")
    elif args.start:
        start(engine)
    elif args.watch and args.lane_fd is not None:
        engine.watch(args.lane_fd)
    elif args.worker and args.lane_fd is not None and args.gate_fd is not None:
        engine.worker(args.worker, args.lane_fd, args.gate_fd)
    else:
        parser.error('Missing original inherited lane or gate descriptor')
