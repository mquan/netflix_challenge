"""Dispatch one authorized own18 CPU phase."""
import argparse

import upstream_tree_own18_execution_v1 as execution


def main(phase):
    captured = execution.authorize(phase)
    guard = execution.supervision.Guard(execution.control(phase, captured, 'worker'))
    guard()

    import upstream_tree_own18_calibration_v1 as study
    import verify_upstream_tree_own18_calibration_v1 as replay

    if phase == 'known':
        study.terminal.durable_directory(study.REPORT, study.ROOT, guard)
        study.terminal.durable_directory(study.ART, study.ROOT, guard)
    operations = dict(known=study.known, freeze=study.frozen, preaudit=replay.verify,
                      audit=replay.audit, canonical=replay.canonical)
    operations[phase](guard)
    receipt = execution.phase_receipt(phase)
    execution.validate_result(phase, receipt)
    execution.save(execution.RESULTS / (phase + '.json'), receipt, guard)
    print(receipt['state'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=execution.PHASES, required=True)
    main(parser.parse_args().phase)
