"""Post-save MP4 evaluation only: no candidate optimization or codec reruns."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

EXPECTED = {
    'Jockey': {'clean': .0762, 'mse': .2757, 'lpips': .3561},
    'Bosphorus': {'clean': .0790, 'mse': .1865, 'lpips': .2896},
    'HoneyBee': {'clean': .0315, 'mse': .1398, 'lpips': .2109},
}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def discover(root, out):
    rows = []
    for seq, methods in EXPECTED.items():
        for method, value in methods.items():
            hits = []
            for p in root.glob(f'*/{seq}/gop0/metrics.json'):
                m = json.loads(p.read_text(encoding='utf-8-sig'))
                video = p.with_name('reconstructed.mp4')
                if abs(float(m.get('LPIPS', -1)) - value) < .00005 and video.is_file():
                    # Historical staged runs must not enter the fresh MSE baseline.
                    if method == 'mse' and 'vae_content_rgb_v1' not in str(p):
                        continue
                    hits.append((p, video))
            if not hits:
                raise ValueError(f'No matching saved video: {seq}/{method}; expected LPIPS={value}')
            hashes = {digest(v) for _, v in hits}
            if len(hashes) != 1:
                raise ValueError(f'Ambiguous {seq}/{method}: ' + ', '.join(str(v) for _, v in hits))
            p, v = sorted(hits)[0]
            rows.append(dict(Sequence=seq, Method=method, Video=str(v.resolve()),
                             OriginalMetrics=str(p.resolve()), SHA256=digest(v)))
    write_csv(out / 'manifest.csv', rows)
    return rows


def load_video(path):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != 33 or any(x.shape != (720, 1280, 3) for x in frames):
        raise ValueError(f'Expected exactly 33 RGB 720p frames: {path}')
    return np.stack(frames)


def source_frames(path):
    # Match the production loader exactly, rather than switching YUV conversion.
    import cv2
    import numpy as np
    frames = []
    with path.open('rb') as f:
        for _ in range(33):
            raw = f.read(720 * 1280 * 3 // 2)
            if len(raw) != 720 * 1280 * 3 // 2:
                raise ValueError(f'Source contains fewer than 33 frames: {path}')
            a = np.frombuffer(raw, np.uint8)
            y = a[:921600].reshape(720, 1280)
            u = cv2.resize(a[921600:1152000].reshape(360, 640), (1280, 720))
            v = cv2.resize(a[1152000:].reshape(360, 640), (1280, 720))
            frames.append(cv2.cvtColor(np.stack([y, u, v], -1), cv2.COLOR_YUV2RGB))
    return np.stack(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('exp_flf2v/results_720p'))
    p.add_argument('--data', type=Path, default=Path(r'D:\yzb and lmk\dataset-720P\UVG'))
    p.add_argument('--manifest', type=Path)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    out = a.results / 'saved_video_independent_eval_v1'
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(a.manifest.open(encoding='utf-8-sig'))) if a.manifest else discover(a.results, out)
    if {(r['Sequence'], r['Method']) for r in rows} != {(s, m) for s in EXPECTED for m in EXPECTED[s]} or len(rows) != 9:
        raise ValueError('Manifest must contain exactly clean/mse/lpips for each of the three sequences')
    for r in rows:
        if digest(Path(r['Video'])) != r['SHA256']:
            raise ValueError('Video hash mismatch: ' + r['Video'])
    import numpy as np
    import torch
    import lpips
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('arial.ttf', 26)
    except OSError:
        font = ImageFont.load_default()
    nets = {name: lpips.LPIPS(net=name, version='0.1').eval().to(a.device) for name in ('alex', 'vgg')}
    all_frames, summaries = [], []
    metadata = dict(scope='post-save MP4 reevaluation; not original in-memory metrics',
                    torch=torch.__version__, lpips_version='0.1',
                    frames='0..32, no resizing', visual_frames=[8, 16, 24],
                    roi=[480, 180, 800, 500], selection='fixed center ROI, not selected by attack score',
                    source_conversion='production YUV loader: bilinear UV upsampling, cv2 COLOR_YUV2RGB',
                    sources={})
    for seq in EXPECTED:
        src_path = a.data / f'{seq}_720p.yuv'
        src = source_frames(src_path)
        metadata['sources'][seq] = dict(path=str(src_path), sha256=digest(src_path))
        videos = {}
        for method in ('clean', 'mse', 'lpips'):
            row = next(r for r in rows if r['Sequence'] == seq and r['Method'] == method)
            video = load_video(Path(row['Video']))
            videos[method] = video
            frame_rows = []
            with torch.no_grad():
                for i in range(33):
                    target = torch.from_numpy(src[i].copy()).permute(2, 0, 1)[None].float().to(a.device) / 127.5 - 1
                    rec = torch.from_numpy(video[i].copy()).permute(2, 0, 1)[None].float().to(a.device) / 127.5 - 1
                    mse = np.mean((src[i].astype(np.float64) - video[i]) ** 2)
                    fr = dict(Sequence=seq, Method=method, Frame=i,
                              PSNR=float(10 * np.log10(255 ** 2 / mse)) if mse else float('inf'),
                              AlexLPIPS=float(nets['alex'](rec, target).mean()),
                              VGGLPIPS=float(nets['vgg'](rec, target).mean()))
                    frame_rows.append(fr)
            all_frames.extend(frame_rows)
            summaries.append(dict(Sequence=seq, Method=method,
                                  **{k:float(np.mean([r[k] for r in frame_rows])) for k in ('PSNR', 'AlexLPIPS', 'VGGLPIPS')}))
            write_csv(out / 'frames.csv', all_frames)
            write_csv(out / 'summary.csv', summaries)
            print(seq, method, summaries[-1], flush=True)
        for i in (8, 16, 24):
            canvas = Image.new('RGB', (1280 * 3, 720 + 50), 'white')
            crop = Image.new('RGB', (640 * 3, 690), 'white')
            for j, method in enumerate(('clean', 'mse', 'lpips')):
                im = Image.fromarray(videos[method][i])
                canvas.paste(im, (1280*j, 50))
                ImageDraw.Draw(canvas).rectangle((1280*j+480, 230, 1280*j+800, 550), outline='red', width=3)
                crop.paste(im.crop((480, 180, 800, 500)).resize((640, 640), Image.Resampling.NEAREST), (640*j, 50))
                ImageDraw.Draw(canvas).text((1280*j+15, 10), f'{seq} | frame {i} | {method}', fill='black', font=font)
                ImageDraw.Draw(crop).text((640*j+15, 10), f'{seq} | frame {i} | {method}', fill='black', font=font)
            canvas.save(out / f'{seq}_frame{i:02d}_full.png')
            crop.save(out / f'{seq}_frame{i:02d}_crop.png')
    pairs = []
    for seq in EXPECTED:
        lhs = [r for r in all_frames if r['Sequence'] == seq and r['Method'] == 'mse']
        rhs = [r for r in all_frames if r['Sequence'] == seq and r['Method'] == 'lpips']
        pairs.append(dict(Sequence=seq, Frames=33,
                          **{f'{k}_Change':float(np.mean([b[k]-c[k] for c,b in zip(lhs,rhs)])) for k in ('AlexLPIPS','VGGLPIPS','PSNR')},
                          VGGHigherFrames=sum(b['VGGLPIPS'] > c['VGGLPIPS'] for c,b in zip(lhs,rhs))))
    write_csv(out / 'paired.csv', pairs)
    (out / 'evaluation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('COMPLETE:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
