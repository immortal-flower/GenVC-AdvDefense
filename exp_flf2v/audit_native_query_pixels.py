"""Read-only CPU audit of the submitted v1 first query pair; no model imports."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def pixel_delta(path, expected):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f'Archived input does not match run record: {path}')
    with np.load(path, allow_pickle=False) as z:
        d = z['delta']
    if d.shape != (33,720,1280,3):
        raise ValueError(f'Unexpected input shape: {d.shape}')
    result = np.empty(d.shape, np.int8)
    for i, frame in enumerate(d):
        v = frame * 255
        q = np.rint(v)
        if not np.allclose(v,q,atol=1e-4,rtol=0) or not np.all(np.abs(q)<=4):
            raise ValueError(f'Invalid quantized RGB delta: frame {i}')
        result[i] = q
    return result


def counts(plus, minus):
    return dict(total_pixels=int(np.prod(plus.shape[:-1])),
                plus_vs_original=int(np.any(plus != 0,axis=-1).sum()),
                minus_vs_original=int(np.any(minus != 0,axis=-1).sum()),
                plus_vs_minus=int(np.any(plus != minus,axis=-1).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=Path('exp_flf2v/results_720p/gvcc_native_spsa_jockey_v1_assets'))
    root = p.parse_args().assets
    row = json.loads((root/'spsa_progress.json').read_text(encoding='utf8'))['iteration_rows'][0]
    assert row['iteration'] == 1
    plus, minus = [pixel_delta(root/f'i1_{s}.npz',row[f'{s}_asset_sha256']) for s in ('plus','minus')]
    result = counts(plus, minus)
    print(json.dumps(result, indent=2))
    print('IDENTICAL: no distinct probe pair.' if not result['plus_vs_minus'] else 'DISTINCT: archived inputs differ.')
