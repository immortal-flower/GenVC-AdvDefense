"""Paired FLF2V M80 operating point; run from the laboratory checkout."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

from run_paper_rates import ROOT, UVG_ORDER, check_resume, compare, fingerprint, find_uvg_sequences, write_json


def quality(stream, yuv, g, loss):
    import numpy as np
    import torch
    from PIL import Image
    from run_flf2v_experiment import load_yuv420_frames
    native = np.load(stream, mmap_mode="r", allow_pickle=False)
    if native.dtype != np.uint8 or native.shape != (33, 1088, 1920, 3):
        raise ValueError(f"Unexpected RGB archive: {stream}")
    refs = load_yuv420_frames(str(yuv), 33, start_frame=g*32)
    if len(refs) != 33:
        raise ValueError(f"Short source GOP: {yuv}")
    scores = []
    with torch.inference_mode():
        for ref, pixels in zip(refs, native):
            recon = Image.fromarray(pixels).resize((1920,1080), Image.LANCZOS)
            if ref.size != recon.size:
                raise ValueError("Reference is not native 1080p")
            a,b = [torch.from_numpy(np.array(img)).permute(2,0,1)[None].float()/255
                   for img in (ref,recon)]
            scores.append(dict(PSNR=float(-10*torch.log10((a-b).square().mean()+1e-10)),
                               LPIPS=float(loss(2*a-1,2*b-1).item())))
    return scores


def aggregate(rows):
    frames = [v for r in rows for v in r["unique_frame_scores"]]
    total = {mode:sum(r[mode] for r in rows) for mode in ("packed","rice","combinatorial")}
    return dict(unique_frames=len(frames), total_bytes=total,
                BPP={mode:8*n/(len(frames)*1920*1080) for mode,n in total.items()},
                saving_vs_packed_percent=100*(1-total["combinatorial"]/total["packed"]),
                **{k:sum(v[k] for v in frames)/len(frames) for k in ("PSNR","LPIPS")})


def main():
    import json
    import lpips
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(r"D:\data\UVG"))
    p.add_argument("--checkpoint", type=Path, default=ROOT/"exp_flf2v/Wan2.1-FLF2V-14B-720P")
    a = p.parse_args()
    out = ROOT/"exp_flf2v/results_1080p/paper_M80_v3"
    run = out/"native"
    out.mkdir(parents=True, exist_ok=True)
    files = dict(find_uvg_sequences(str(a.data)))
    if set(files) != set(UVG_ORDER) or not a.checkpoint.is_dir():
        raise ValueError("Check seven UVG files and checkpoint")
    for path in files.values():
        if "1920x1080" not in Path(path).name:
            raise ValueError(f"Expected original 1080p YUV: {path}")
    params = dict(height=1088,width=1920,M=80,K=16384,num_frames_per_gop=33,num_gops=3,
                  ref_quality=4,ref_codec="compressai",steps=20,ddim_tail=3,g_scale=3,seed=42)
    check_resume(out,dict(parameters=params, dit_block_split="half", token_chunk=512,
                          vae_policy="park_gpu1_blocks_then_cpu_on_oom",
                          eval_size=[1920,1080], resize="PIL LANCZOS",
                          checkpoint=str(a.checkpoint.resolve()),python=sys.executable,
                          commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
                          inputs={s:[str(v),fingerprint(Path(v),97*1920*1080*3//2)] for s,v in files.items()}))
    jobs = [(s,g,run/s/f"gop{g}") for s in UVG_ORDER for g in range(3)]
    if any(not (d/"metrics.json").exists() for _,_,d in jobs):
        cmd = [sys.executable,"-u",str(ROOT/"exp_flf2v/run_flf2v_experiment.py"),"--archive_rate_sweep",
               "--output_dir",str(run),"--data_dir",str(a.data.resolve()),"--wan_ckpt",str(a.checkpoint.resolve())]
        for k,v in params.items():
            cmd.extend(["--"+k,str(v)])
        log = out/"M80.log"
        print(f"Starting/resuming M80; GPU progress: {log}",flush=True)
        with log.open("a",encoding="utf-8") as f:
            process = subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="0,1",PYTHONIOENCODING="utf-8",
                                    GVCC_PAPER_VAE_OFFLOAD="1",GVCC_M80_TOKEN_CHUNK="512"))
        if process.returncode:
            from collections import deque
            with log.open(encoding="utf-8", errors="replace") as handle:
                print("".join(deque(handle, maxlen=75)), file=sys.stderr)
            raise SystemExit(process.returncode)
    loss = lpips.LPIPS(net="alex").cpu().eval()
    rows = []
    for s,g,d in jobs:
        dest = out/"comparison"/s/f"gop{g}"
        r = compare(d,dest,80,s,g,1088,1920)
        receipt = dest/"eval1080.json"
        rgb = d/"reconstructed_rgb.npy"
        digest = fingerprint(rgb)
        if receipt.exists():
            q = json.loads(receipt.read_text())
            if q["rgb_sha256"] != digest:
                raise ValueError(f"RGB archive changed: {rgb}")
        else:
            q = dict(rgb_sha256=digest,frames=quality(rgb,files[s],g,loss))
            write_json(receipt,q)
        boundary = r["metrics"]["boundary_bytes"]
        rows.append(dict(sequence=s, unique_frame_scores=q["frames"][int(g>0):],
                         **{k:boundary+r[k]["bytes"] for k in ("packed","rice","combinatorial")}))
        print(f"Verified {s} GOP {g} ({len(rows)}/21)",flush=True)
    write_json(out/"summary1080.json",dict(overall=aggregate(rows),per_sequence={
        s:aggregate([r for r in rows if r["sequence"]==s]) for s in UVG_ORDER}))


if __name__ == "__main__":
    main()
