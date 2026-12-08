"""Resumable frozen-PE trajectories for newly acquired genuine photographs."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

B = Path('/root/saysee_pe_v7')
R = B/'ref_expand_v20'
sys.path.insert(0, str(B/'code'))
from acquire import sha
from extract_fresh import gpu_guard, load, sequence
import pe_speed


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def state(stage, **more):
    write(R/'runs/feature_status.json', dict(stage=stage,
          utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), **more))


def main():
    os.nice(19)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    acquisition = json.loads((R/'runs/acquisition_status.json').read_text())
    if acquisition.get('stage') != 'complete' or not acquisition.get('complete'):
        raise RuntimeError('New real acquisition incomplete')
    rows = json.loads((R/'runs/new_real_manifest.json').read_text())
    if len(rows) != 16000 or any(r['label'] != 0 for r in rows):
        raise ValueError('Wrong new genuine-reference population')
    out = R/'features/new_real'
    out.mkdir(parents=True, exist_ok=True)
    batch = pe_speed.configure()
    config = dict(model='PE-Core-G14-448', checkpoint_sha256='516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f',
                  manifest_sha256=sha(R/'runs/new_real_manifest.json'),
                  extract_sha256=sha(B/'code/extract_fresh.py'),
                  gaussian_sha256=sha(B/'code/trajectory_core.py'),
                  preprocess_sha256=sha(B/'code/preprocess.py'),
                  precision='FP16_encoder_FP32_Gaussian_and_normalization_no_TF32',
                  physical_order=[0, 1, 2, 3, 4],
                  crop_pooling='mean_5_unit_crops_no_postnorm', batch=batch,
                  speed_proof_sha256=sha(B/'runs/speed_benchmark.json'))
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text()) != config:
        raise ValueError('Feature extraction configuration changed')
    write(out/'config.json', config)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    state('loading_frozen_PE', completed=0, total=len(rows), complete=False)
    gpu_guard()
    model = load()
    model.visual.cuda()
    for start in range(0, len(rows), 64):
        count = min(64, len(rows)-start)
        path = out/f'{start:07d}.npz'
        meta = path.with_suffix('.json')
        if path.exists() and meta.exists():
            info = json.loads(meta.read_text())
            if info['fingerprint'] != fingerprint or info['sha256'] != sha(path):
                raise ValueError('Feature shard provenance changed: '+str(path))
        else:
            z = sequence(model, rows[start:start+count], amp=True, batch=batch)
            if z.shape != (count, 5, 1280) or not np.isfinite(z).all():
                raise ValueError('Invalid PE trajectory')
            tmp = path.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez(f, z=z, indices=np.arange(start,start+count))
            tmp.replace(path)
            write(meta, dict(count=count, sha256=sha(path), fingerprint=fingerprint))
        state('extracting_new_real_PE_features', completed=start+count,
              total=len(rows), complete=False)
    write(out/'progress.json', dict(complete=True, completed=len(rows), total=len(rows)))
    state('complete', completed=len(rows), total=len(rows), complete=True)
    print('NEW_REAL_PE_FEATURES_COMPLETE', len(rows), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state('needs_attention', complete=False, error=repr(error))
        raise
