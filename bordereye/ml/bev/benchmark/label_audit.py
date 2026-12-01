"""Compare stored full-strip GT against original, unmodified label text."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..data.wisar import WISAR3D_CLASSES


def read_raw_labels(path):
    boxes, classes = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 8 or fields[0] not in WISAR3D_CLASSES:
            raise ValueError(f'Unknown/malformed label: {path}: {line}')
        boxes.append(list(map(float, fields[1:])))
        classes.append(WISAR3D_CLASSES.index(fields[0]))
    return np.asarray(boxes, float).reshape(-1, 7), np.asarray(classes, int)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--labels-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    results = {}
    for split in ('train', 'test'):
        count = objects = swaps = 0
        mismatches = []
        by_class = {name: 0 for name in WISAR3D_CLASSES}
        for path in sorted((args.dataset_dir / split).glob('wisar_*.npz')):
            frame = path.stem.removeprefix('wisar_')
            raw, classes = read_raw_labels(args.labels_dir / (frame + '.txt'))
            canonical = raw.copy()
            swap = raw[:, 3] < raw[:, 4]
            canonical[swap, 3] = raw[swap, 4]
            canonical[swap, 4] = raw[swap, 3]
            canonical[swap, 6] += np.pi / 2
            with np.load(path, allow_pickle=False) as data:
                stored = data['boxes_valid']
                ok = (str(data['source_frame']).zfill(6) == frame
                      and np.array_equal(data['box_classes'], classes)
                      and stored.shape == canonical.shape
                      and np.allclose(stored, canonical.astype(np.float32), rtol=0, atol=1e-6))
            if not ok:
                mismatches.append(frame)
            count += 1
            objects += len(raw)
            swaps += int(swap.sum())
            for c in classes[swap]:
                by_class[WISAR3D_CLASSES[c]] += 1
        results[split] = dict(frames=count, objects=objects, canonicalization_matches=not mismatches and count > 0,
            mismatched_frames=mismatches, swapped_length_width_boxes=swaps, swaps_by_class=by_class)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
