"""Tiny native GVCC-in-the-loop SPSA pilot (one 33-frame 720p GOP).

Every objective query runs the unchanged native encoder/decoder and reads its
LPIPS metric. SPSA estimates an input-perturbation gradient from two queries;
no codec/model parameters are updated and no differentiable codec is assumed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp_flf2v.run_flf2v_experiment import load_yuv420_frames
from exp_flf2v.run_vae_warmstart_batch import codec_command
from exp_flf2v.search_native_rgb_input import atomic_json, read_metrics, sha256


def project_pixels(control, epsilon):
    return control.clamp(-epsilon, epsilon)


def lift_control(control, height=720, width=1280):
    # control: [1,3,Tc,Hc,Wc], outputs [T,3,H,W]
    return F.interpolate(control, size=(33, height, width), mode='trilinear',
                         align_corners=False)[0].permute(1, 0, 2, 3)


def make_delta(original, control):
    # Work in pixel units so the L-infinity constraint has an intuitive scale.
    lifted = lift_control(control).permute(0, 2, 3, 1).cpu().numpy()
    rgb = np.rint(original * 255).astype(np.int16)
    perturbed = np.clip(rgb + np.rint(lifted).astype(np.int16),
                        0, 255).astype(np.uint8)
    return perturbed.astype(np.float32) / 255. - original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--wan_ckpt', type=Path, required=True)
    p.add_argument('--results_root', type=Path, default=Path('exp_flf2v/results_720p'))
    p.add_argument('--tag', default='gvcc_native_spsa_jockey_v1')
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--epsilon_pixels', type=float, default=4.)
    p.add_argument('--alpha_pixels', type=float, default=.5)
    p.add_argument('--spsa_scale', type=float, default=.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--plan_only', action='store_true')
    a = p.parse_args()
    if a.iterations < 1 or a.iterations > 8 or a.epsilon_pixels != 4:
        p.error('Pilot supports 1–8 iterations and the established 4-pixel bound.')
    if a.alpha_pixels <= 0 or a.spsa_scale <= 0:
        p.error('Step sizes must be positive.')
    if not a.data.is_file() or not (a.wan_ckpt / 'Wan2.1_VAE.pth').is_file():
        p.error('Data or Wan VAE checkpoint is missing.')
    n_queries = 2 * a.iterations + 2
    print(f'Plan: Jockey GOP0, 720p exact GVCC forward, LPIPS objective, '
          f'SPSA {a.iterations} updates ({n_queries} native codec evaluations).')
    print('Only input perturbation is updated; GVCC weights/codec remain frozen. '
          'Low-dimensional control grid: 5 temporal x 3 channel x 24 x 40 spatial.')
    if a.plan_only:
        return

    # Zero start, convex interpolation and round-to-even: the first pair
    # necessarily vanishes on the integer pixel grid for this configuration.
    if a.spsa_scale <= .5:
        p.error('Identical first query pair after 8-bit rounding; no native codec job started.')

    frames = load_yuv420_frames(str(a.data), 33)
    if len(frames) != 33 or any(f.size != (1280, 720) for f in frames):
        raise ValueError('Expected one complete 33-frame 1280x720 GOP.')
    original = np.stack([np.asarray(f) for f in frames]).astype(np.float32) / 255.
    root = a.results_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    assets = root / f'{a.tag}_assets'
    assets.mkdir(parents=True, exist_ok=True)
    summary_path = assets / 'spsa_progress.json'
    script = Path(__file__).with_name('run_flf2v_experiment.py').resolve()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    generator = torch.Generator(device=device).manual_seed(a.seed)
    control = torch.zeros((1, 3, 5, 24, 40), device=device)
    momentum = torch.zeros_like(control)
    rows = []

    def evaluate(query, value):
        delta = make_delta(original, value)
        asset = assets / f'{query}.npz'
        np.savez_compressed(asset, delta=delta)
        run = f'{a.tag}_{query}'
        command = codec_command(a.python, script, a.data.resolve(),
                                a.wan_ckpt.resolve(), root, run, asset, 4)
        subprocess.run(command, check=True)
        metrics_path = root / run / 'Jockey' / 'gop0' / 'metrics.json'
        metrics = read_metrics(metrics_path)
        if metrics['InputLinfPixel'] > 4.001:
            raise RuntimeError(f'Input bound violated: {metrics["InputLinfPixel"]}')
        return float(metrics['LPIPS']), metrics, sha256(asset), sha256(metrics_path)

    try:
        zero_lpips, zero_metrics, zero_hash, zero_mhash = evaluate(
            'clean_reference', control)
        for iteration in range(a.iterations):
            direction = torch.empty_like(control).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
            plus = project_pixels(control + a.spsa_scale * direction, a.epsilon_pixels)
            minus = project_pixels(control - a.spsa_scale * direction, a.epsilon_pixels)
            f_plus, m_plus, h_plus, mh_plus = evaluate(f'i{iteration+1}_plus', plus)
            f_minus, m_minus, h_minus, mh_minus = evaluate(f'i{iteration+1}_minus', minus)
            grad = ((f_plus - f_minus) / (2 * a.spsa_scale)) * direction
            momentum.mul_(.8).add_(grad, alpha=.2)
            control = project_pixels(control + a.alpha_pixels * momentum.sign(),
                                     a.epsilon_pixels)
            row = dict(iteration=iteration + 1, lpips_plus=f_plus,
                       lpips_minus=f_minus, estimated_directional_derivative=
                       (f_plus-f_minus)/(2*a.spsa_scale),
                       plus_psnr=m_plus['PSNR'], minus_psnr=m_minus['PSNR'],
                       plus_input_mse=m_plus['InputMSE'], minus_input_mse=m_minus['InputMSE'],
                       plus_asset_sha256=h_plus, minus_asset_sha256=h_minus,
                       plus_metrics_sha256=mh_plus, minus_metrics_sha256=mh_minus)
            rows.append(row)
            atomic_json(summary_path, dict(status='running', method='SPSA',
                        objective='native GVCC LPIPS', seed=a.seed,
                        epsilon_pixels=4, iteration_rows=rows,
                        note='SPSA is a noisy black-box gradient estimate; exact native forward, no codec parameter updates.'))
            print(f'[SPSA {iteration+1}/{a.iterations}] LPIPS +={f_plus:.4f}, '
                  f'-={f_minus:.4f}', flush=True)
        final_lpips, final_metrics, final_hash, final_mhash = evaluate(
            'final_candidate', control)
        atomic_json(summary_path, dict(status='completed', method='SPSA',
                    objective='native GVCC LPIPS', seed=a.seed,
                    clean_lpips=zero_lpips, clean_psnr=zero_metrics['PSNR'],
                    clean_asset_sha256=zero_hash, clean_metrics_sha256=zero_mhash,
                    epsilon_pixels=4, iteration_rows=rows,
                    final_lpips=final_lpips, final_psnr=final_metrics['PSNR'],
                    final_input_mse=final_metrics['InputMSE'],
                    final_input_linf_pixel=final_metrics['InputLinfPixel'],
                    final_bpp=final_metrics['BPP'], final_asset_sha256=final_hash,
                    final_metrics_sha256=final_mhash,
                    note='Exact native GVCC forward; SPSA gradient estimate; one-sequence pilot only.'))
        print(f'COMPLETE: {summary_path}', flush=True)
    except Exception as exc:
        atomic_json(summary_path, dict(status='failed', error=repr(exc),
                    iteration_rows=rows, method='SPSA', objective='native GVCC LPIPS'))
        raise


if __name__ == '__main__':
    main()
