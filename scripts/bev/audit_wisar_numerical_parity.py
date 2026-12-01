"""Run pinned upstream WiSAR evaluator and local kernel on identical exports.

Requires nuscenes-devkit in a separate environment. No training or inference.
Upstream sources are imported unchanged without importing OpenPCDet's CUDA ops.
"""
import argparse
import importlib.util
import importlib.metadata
import json
import sys
import types
from pathlib import Path

import numpy as np

from bordereye.ml.bev.benchmark import evaluate_predictions
from bordereye.ml.bev.benchmark.provenance import sha256_file
from bordereye.ml.bev.benchmark.upstream_audit import audit_upstream
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from bordereye.ml.bev.benchmark.label_audit import read_raw_labels


def load_upstream(root):
    package = types.ModuleType('_wisar_audit_upstream')
    package.__path__ = [str(root / 'pcdet/datasets/wisar3d')]
    sys.modules[package.__name__] = package
    name = package.__name__ + '.wisar3d_nuscenes_eval'
    spec = importlib.util.spec_from_file_location(name, Path(package.__path__[0]) / 'wisar3d_nuscenes_eval.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream-root', type=Path, required=True)
    p.add_argument('--evaluation-dir', type=Path, required=True)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--raw-labels-dir', type=Path, help='Use original label text, without L/W or yaw canonicalization')
    args = p.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    protocol = audit_upstream(args.upstream_root)
    if not protocol['configuration_match'] or protocol['upstream_dirty']:
        raise ValueError('Require matching configuration and clean upstream checkout')
    upstream = load_upstream(args.upstream_root)
    metadata_path = args.evaluation_dir / 'wisar22_official_metrics.json'
    metadata = json.loads(metadata_path.read_text())
    partition = {'test': 'test', 'validation': 'train'}[metadata['split']]
    gt = {c: {} for c in WISAR3D_CLASSES}
    gt_annos, frame_ids = [], set()
    for name in metadata['tile_names']:
        if Path(name).name != name:
            raise ValueError('Expected tile basename')
        with np.load(args.dataset_dir / partition / name, allow_pickle=False) as data:
            frame = str(data['source_frame']).zfill(6)
            boxes = data['boxes_valid'].astype(float).reshape(-1, 7)
            labels = data['box_classes'].astype(int)
        if args.raw_labels_dir:
            boxes, labels = read_raw_labels(args.raw_labels_dir / (frame + '.txt'))
        if frame in frame_ids:
            raise ValueError('Repeated source frame')
        frame_ids.add(frame)
        for i, c in enumerate(WISAR3D_CLASSES):
            gt[c][frame] = boxes[labels == i]
        gt_annos.append(dict(frame_id=frame, gt_boxes_lidar=boxes,
                             name=np.array([WISAR3D_CLASSES[i] for i in labels])))
    predictions = {c: [] for c in WISAR3D_CLASSES}
    by_frame = {f: [] for f in frame_ids}
    pred_path = args.evaluation_dir / 'wisar22_predictions.jsonl'
    invalid = 0
    with pred_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            predictions[row['class']].append(row)
            by_frame[row['frame']].append(row)
            invalid += int(min(row[k] for k in ('length', 'width', 'height')) <= 0)
    det_annos = []
    for annotation in gt_annos:
        frame = annotation['frame_id']
        rows = by_frame[frame]
        boxes = np.array([[r[k] for k in ('cx','cy','z','length','width','height','yaw_rad')] for r in rows]).reshape(-1,7)
        det_annos.append(dict(frame_id=frame, boxes_lidar=boxes,
            name=np.array([r['class'] for r in rows]), score=np.array([r['score'] for r in rows]),
            pred_labels=np.array([WISAR3D_CLASSES.index(r['class']) + 1 for r in rows])))
    args.out_dir.mkdir(parents=True)
    provenance = dict(protocol=protocol, prediction_sha256=sha256_file(pred_path),
        ground_truth_source=str(args.raw_labels_dir.resolve()) if args.raw_labels_dir else 'stored_npz',
        manifest_sha256=sha256_file(metadata_path), frames=len(frame_ids),
        nonpositive_dimension_predictions=invalid,
        packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
    (args.out_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    print(f'Loaded {len(frame_ids)} frames; {invalid} non-positive dimension predictions retained unchanged.', flush=True)
    local = evaluate_predictions(gt, predictions)
    (args.out_dir / 'local.json').write_text(json.dumps(local, indent=2))
    print('Local evaluation complete; starting unmodified upstream evaluator.', flush=True)
    from _wisar_audit_upstream.wisar3d_eval_utils import eval_cfg
    try:
        evaluator = upstream.NuScenesEval(gt_annos, det_annos,
            upstream.DetectionConfig.deserialize(eval_cfg), str(args.out_dir / 'upstream'), verbose=True)
        metrics, _ = evaluator.evaluate()
        result = dict(mAP=metrics.mean_ap, NDS=metrics.nd_score,
            mATE=metrics.tp_errors['trans_err'], mASE=metrics.tp_errors['scale_err'],
            mAOE_rad=metrics.tp_errors['orient_err'])
        delta = {k: result[k] - local[k] for k in result}
        report = dict(upstream=result, local={k:local[k] for k in result},
            delta=delta, all_close_1e_10=all(abs(v) <= 1e-10 for v in delta.values()))
        (args.out_dir / 'comparison.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        (args.out_dir / 'upstream_failure.json').write_text(json.dumps(dict(
            error_type=type(exc).__name__, message=str(exc),
            note='No predictions repaired or removed. Numerical parity not established.'), indent=2))
        raise


if __name__ == '__main__':
    main()
