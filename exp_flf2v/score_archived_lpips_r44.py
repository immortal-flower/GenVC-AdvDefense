"""Score existing, provenance-checked RGB inputs. Never creates perturbations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid

from run_vae_warmstart_batch import codec_command, write_csv
from search_native_rgb_input import read_metrics, sha256, atomic_json

BASE = {'Bosphorus': 0.1865, 'HoneyBee': 0.1398}  # reported fresh MSE r44, seed 42


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('exp_flf2v/results_720p'))
    p.add_argument('--data', type=Path, default=Path(r'D:\yzb and lmk\dataset-720P\UVG'))
    p.add_argument('--checkpoint', type=Path, default=Path('exp_flf2v/Wan2.1-FLF2V-14B-720P'))
    a = p.parse_args()
    root = a.results.resolve()
    if not root.is_dir():
        p.error(f'Missing results directory: {root}')
    reports = []
    for f in root.glob('*/generation.json'):
        report = json.loads(f.read_text(encoding='utf-8-sig'))
        cfg = report.get('configuration', {})
        if (report.get('status') == 'completed'
                and cfg.get('objective') == 'LPIPS_Alex(VAE(x+delta), x)'
                and cfg.get('temporal_window') == 5 and cfg.get('seed') == 42
                and cfg.get('experiment') == 'fresh zero-start source RGB; not historical staged r44'):
            for item in report.get('assets', []):
                if (item.get('round'),item.get('epsilon'),item.get('kind')) == (44,4,'candidate'):
                    reports.append((cfg['data_sha256'], f.parent, item))

    out = root/'archived_lpips_r44_scores_v1'
    out.mkdir(exist_ok=True)
    script = Path(__file__).with_name('run_flf2v_experiment.py').resolve()
    rows = []
    for seq, baseline in BASE.items():
        row = dict(Sequence=seq, Status='missing_candidate', MSE_method_LPIPS=baseline,
                   LPIPS=None, DeltaVsMSE=None, PSNR=None, InputMSE=None,
                   InputLinfPixel=None, BPP=None, Metrics=None)
        rows.append(row)
        data = (a.data/f'{seq}_720p.yuv').resolve()
        if reports and not data.is_file():
            row['Status'] = 'missing_source_video'
        elif reports:
            digest = sha256(data)
            matches = [(d,i) for h,d,i in reports if h == digest]
            if len({i['sha256'] for _,i in matches}) > 1:
                row['Status'] = 'ambiguous_candidates'
            elif matches:
                folder,item = matches[0]
                asset = folder/item['file']
                if sha256(asset) != item['sha256']:
                    raise ValueError(f'Candidate hash mismatch: {asset}')
                receipt = out/f'{seq}.json'
                identity = [digest,item['sha256'],sha256(script),str(a.checkpoint.resolve())]
                old = json.loads(receipt.read_text(encoding='utf8')) if receipt.exists() else {}
                metric = Path(old.get('metrics',''))
                if not (identity == old.get('identity') and metric.is_file() and sha256(metric)==old.get('hash')):
                    run = 'archived_r44_score_'+seq+'_'+uuid.uuid4().hex[:12]
                    cmd = codec_command(sys.executable,script,data,a.checkpoint.resolve(),root,run,asset,4)
                    cmd[cmd.index('--sequences')+1] = seq
                    subprocess.run(cmd,check=True)
                    metric = root/run/seq/'gop0/metrics.json'
                m = read_metrics(metric)
                if m['InputLinfPixel'] > 4.001 or abs(m['InputMSE']-item['input_MSE'])>1e-9:
                    raise ValueError(f'Native input does not match archived input: {seq}')
                atomic_json(receipt,dict(identity=identity,metrics=str(metric),hash=sha256(metric)))
                row.update(Status='scored', DeltaVsMSE=round(m['LPIPS']-baseline,4),
                           Metrics=str(metric), **{k:m[k] for k in ('LPIPS','PSNR','InputMSE','InputLinfPixel','BPP')})
        print(seq, row['Status'], 'LPIPS:',row['LPIPS'], flush=True)
        write_csv(out/'summary.csv',rows)
    print('Summary:',out/'summary.csv',flush=True)


if __name__ == '__main__':
    main()
