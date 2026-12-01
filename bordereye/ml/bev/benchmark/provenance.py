"""Read-only provenance and split checks. Never infer scene independence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit_split(train: list[str], validation: list[str], scenes: dict[str, str] | None = None) -> dict:
    """Audit explicit manifests; missing scene labels produce unknown, not pass."""
    overlap = sorted(set(train) & set(validation))
    duplicates = len(train) != len(set(train)) or len(validation) != len(set(validation))
    scene_overlap = None
    scene_status = 'unknown'
    if scenes is not None and all(name in scenes and scenes[name] for name in train + validation):
        scene_overlap = sorted({scenes[n] for n in train} & {scenes[n] for n in validation})
        scene_status = 'fail' if scene_overlap else 'pass'
    return dict(train_count=len(train), validation_count=len(validation),
        frame_overlap=overlap, duplicate_entries=duplicates,
        frame_status='fail' if overlap or duplicates or not train or not validation else 'pass',
        scene_status=scene_status, scene_overlap=scene_overlap)


def audit_checkpoint(path: str | Path, *, scenes: dict[str, str] | None = None) -> dict:
    """Read a trusted local PyTorch checkpoint (pickle); do not use on downloads."""
    import torch
    path = Path(path).resolve()
    ck = torch.load(path, map_location='cpu', weights_only=False)
    train, validation = list(ck.get('train_tiles', [])), list(ck.get('val_tiles', []))
    return dict(schema_version=1, checkpoint=str(path), sha256=sha256_file(path),
        architecture=ck.get('arch', ck.get('args', {}).get('arch')),
        epoch=ck.get('epoch'), split=audit_split(train, validation, scenes),
        channel_names=ck.get('channel_names'), normalization=ck.get('norm_config'),
        upstream_evaluator_parity='not_verified',
        input_feature_leakage_audit='not_verified',
        note='Frame disjointness alone does not establish scene independence or absence of feature leakage.')


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--scenes', type=Path, help='JSON mapping tile basename to scene ID')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    scenes = json.loads(args.scenes.read_text()) if args.scenes else None
    report = audit_checkpoint(args.checkpoint, scenes=scenes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
