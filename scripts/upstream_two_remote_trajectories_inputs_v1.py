"""Read complete, bound remote prediction queries in canonical row order."""

from contextlib import contextmanager, ExitStack
import hashlib
import os
from pathlib import Path

import numpy as np

from upstream_factored_rbm_admission import file_identity, mapped
from upstream_factored_rbm_inputs import verify_files
import upstream_two_remote_trajectories_sources_v1 as sources


ROOT = sources.ROOT
COUNTS = {'probex': sources.ROWS['known'], 'qual': sources.ROWS['qualifying']}
NATIVE_KNOWN_ROWS = sources.ROWS['native_holdout']
LOCAL = 'upstream-own391-paired-data'


def known_population(guard):
    """Use the original five folds and matched local B391 known ridge control."""
    report = ROOT / 'experiments' / LOCAL
    run = ROOT / 'artifacts' / LOCAL
    manifest_path = report / 'manifest.json'
    independent_path = report / 'independent-verification.json'
    bindings = {}
    guard()
    manifest = sources.runtime.read(manifest_path)
    proof = sources.runtime.read(independent_path)
    if (proof['state'] != 'complete_independent_matched_B391_all_operators_statistics_ridge_and_stored_predictions'
            or proof['manifest_sha256'] != sources.bind_path(bindings, manifest_path)
            or proof['source_sha256'] != manifest['source_sha256']
            or proof['every_full_operator_statistic_solve_and_prediction_bit_equal'] is not True
            or proof['matched_B_known_and_qualifying'] is not True
            or proof['qualifying_labels_read'] is not False or manifest['qualifying_labels_read'] is not False
            or manifest['rows'] != COUNTS['probex'] or manifest['qualifying_rows'] != COUNTS['qual']
            or proof['ridge_prediction_sha256'] != manifest['prepared_sha256']['ridge.f32']):
        raise ValueError('Complete original known fold/control data and independent B391 replay required')
    sources.bind_path(bindings, independent_path)
    known = {name: str((run / filename).relative_to(ROOT)) for name, filename in
             (('labels', 'labels.npy'), ('groups', 'groups.npy'), ('control', 'ridge.f32'))}
    sources.runtime.ops.merge_bindings(bindings, {
        relative: manifest['prepared_sha256'][Path(relative).name] for relative in known.values()
    })
    return known, bindings, verify_files(ROOT, bindings, guard)


def npy_vector(stack, path, record, dtype, count):
    values = stack.enter_context(mapped(path, record))
    if (values.dtype != np.dtype(dtype) or values.shape != (count,)
            or values.offset + values.nbytes != record['bytes']):
        raise ValueError('Exact original NPY query schema and complete payload required')
    return values


@contextmanager
def raw_control(path, record, count):
    with path.open('rb') as stream:
        before = file_identity(os.fstat(stream.fileno()))
        if before != record['identity'] or record['bytes'] != count * 4:
            raise ValueError('Complete originally bound raw control vector required')
        values = np.memmap(stream, mode='r', dtype='<f4', shape=(count,))
        try:
            yield values
        finally:
            values._mmap.close()
            if before != file_identity(os.fstat(stream.fileno())) or before != file_identity(path.stat()):
                raise ValueError('Original control identity changed during use')


@contextmanager
def known_arrays(known, records, guard):
    count = COUNTS['probex']
    with ExitStack() as stack:
        result = {}
        for name, dtype in (('labels', '<f8'), ('groups', 'i1')):
            guard()
            rel = known[name]
            result[name] = npy_vector(stack, ROOT / rel, records[rel], dtype, count)
        guard()
        control = known['control']
        result['control'] = stack.enter_context(raw_control(ROOT / control, records[control], count))
        yield result


@contextmanager
def query_blocks(query, candidates, retained, records, guard):
    """Yield an ordered block reader; certify all streams, including aliases, on exit."""
    if query not in COUNTS:
        raise ValueError('Original known or qualifying query required')
    count = COUNTS[query]
    all_ids = [row['id'] for row in candidates]
    active = {row['id']: index for index, row in enumerate(retained)}
    if (not active or len(active) != len(retained) or len(set(all_ids)) != len(all_ids)
            or not set(active).issubset(all_ids)):
        raise ValueError('Unique complete ordered candidate identities required')
    native_count = NATIVE_KNOWN_ROWS if query == 'probex' else count
    with ExitStack() as stack:
        projection = None
        if query == 'probex':
            key = sources.ROW_MAP
            projection = npy_vector(stack, ROOT / key, records[key], '<i8', count)
        streams = []
        for row in candidates:
            guard()
            if row['known_row_map'] != sources.ROW_MAP:
                raise ValueError('Original canonical native-to-known projection required')
            rel = row['paired_files'][query]
            array = npy_vector(stack, ROOT / rel, records[rel], '<f4', native_count)
            streams.append((row, array, hashlib.sha256()))
        offset = 0

        def read(lo, hi):
            nonlocal offset
            guard()
            if lo != offset or not lo < hi <= count or hi - lo > 8192:
                raise ValueError('All original query rows must be read once in bounded order')
            selector = slice(lo, hi) if projection is None else projection[lo:hi]
            if projection is not None and np.any((selector < 0) | (selector >= native_count)):
                raise ValueError('Original native row map contains an out-of-bounds index')
            matrix = np.empty((hi - lo, len(active)), dtype='<f4')
            for row, values, digest in streams:
                block = values[selector]
                if not np.isfinite(block).all():
                    raise ValueError('Every raw remote prediction must remain finite before clipping')
                clipped = np.clip(block, 0, 6).astype('<f4', copy=False)
                digest.update(clipped.tobytes())
                column = active.get(row['id'])
                if column is not None:
                    matrix[:, column] = clipped
            offset = hi
            return matrix

        yield read
        if offset != count:
            raise ValueError('Full original prediction query was not consumed')
        for row, _, digest in streams:
            if digest.hexdigest() != row['clipped_pair_sha256'][query]:
                raise ValueError("Original complete clipped query hash changed for " + row['id'])
        guard()
