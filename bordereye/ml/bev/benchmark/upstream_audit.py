"""Static protocol comparison against an explicitly supplied upstream checkout.

Parses literal configuration without importing/executing upstream Python code.
This is not a replacement for running both evaluators on identical predictions.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path

from .provenance import sha256_file
from .wisar22 import (DISTANCE_THRESHOLDS_M, PI_ORIENTATION_NAMES,
                      NO_ORIENTATION_NAMES, MIN_RECALL, MIN_PRECISION, MEAN_AP_WEIGHT)
from ..data.wisar import WISAR3D_CLASSES


def literal_assignments(path: Path) -> dict:
    values = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    return values


def audit_upstream(root: Path) -> dict:
    directory = root / 'pcdet/datasets/wisar3d'
    config = directory / 'wisar3d_eval_utils.py'
    evaluator = directory / 'wisar3d_nuscenes_eval.py'
    values = literal_assignments(config)
    cfg = values['eval_cfg']
    checks = dict(
        classes=values['DETECTION_NAMES'] == list(WISAR3D_CLASSES),
        distance_thresholds={k: tuple(v) for k, v in cfg['dist_ths'].items()} == DISTANCE_THRESHOLDS_M,
        tp_thresholds=cfg['dist_th_tp'] == {k: v[1] for k, v in DISTANCE_THRESHOLDS_M.items()},
        pi_symmetry=set(values['PI_ORIENTATION_NAMES']) == PI_ORIENTATION_NAMES,
        no_orientation=set(values['NO_ORIENTATION_NAMES']) == NO_ORIENTATION_NAMES,
        min_recall=cfg['min_recall'] == MIN_RECALL,
        min_precision=cfg['min_precision'] == MIN_PRECISION,
        nds_ap_weight=cfg['mean_ap_weight'] == MEAN_AP_WEIGHT,
    )
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    return dict(schema_version=1, upstream_url='https://github.com/oshrout/WiSAR3D',
        upstream_commit=commit,
        upstream_dirty=bool(subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip()),
        file_sha256={p.name: sha256_file(p) for p in (config, evaluator)},
        checks=checks, configuration_match=all(checks.values()),
        max_boxes_per_sample=cfg['max_boxes_per_sample'],
        numerical_parity='not_verified',
        note='Static configuration equality only. Does not verify frame IDs, input features, numeric kernels or exported boxes.')


def audit_frame_files(root: Path, dataset: Path) -> dict:
    """Compare official IDs to NPZ basenames; not an NPZ content audit."""
    report = {}
    for official, local in [('train', 'train'), ('val', 'test')]:
        path = root / 'data/wisar3d/ImageSets' / (official + '.txt')
        ids = [s.strip().zfill(6) for s in path.read_text().splitlines() if s.strip()]
        actual = {p.stem.removeprefix('wisar_') for p in (dataset / local).glob('wisar_*.npz')}
        report[official] = dict(official_count=len(ids), local_count=len(actual),
            manifest_sha256=sha256_file(path), missing=sorted(set(ids) - actual),
            extra=sorted(actual - set(ids)),
            match=len(ids) == len(set(ids)) and set(ids) == actual)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit_upstream(args.upstream_root.resolve())
    if args.dataset_dir:
        result['frame_files'] = audit_frame_files(args.upstream_root.resolve(), args.dataset_dir.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
