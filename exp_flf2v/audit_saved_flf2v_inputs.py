"""Audit independently supplied inputs and already-saved FLF2V artifacts.

No perturbation generation, codec execution, or model-weight updates.
Optional LPIPS reevaluation reads existing reconstructed MP4 files only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SHAPE = (33, 720, 1280, 3)
GROUPS = ("clean", "two_term", "three_term")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_frames(path, gop):
    import cv2
    h, w = SHAPE[1:3]
    n = h*w
    size = n*3//2
    frames = []
    with path.open("rb") as f:
        f.seek(gop*32*size)
        for _ in range(33):
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"Short source GOP {gop}: {path}")
            a = np.frombuffer(data, dtype=np.uint8)
            y = a[:n].reshape(h, w)
            u = cv2.resize(a[n:n+n//4].reshape(h//2, w//2), (w, h))
            v = cv2.resize(a[n+n//4:].reshape(h//2, w//2), (w, h))
            frames.append(cv2.cvtColor(np.stack([y,u,v], -1), cv2.COLOR_YUV2RGB))
    return np.stack(frames)


def audit_pixels(ref, received, epsilon, intended=None, anchors_only=True):
    if received.shape != ref.shape or received.dtype != np.uint8 or ref.dtype != np.uint8:
        raise ValueError("Expected matching uint8 RGB archives")
    d = received.astype(np.int16) - ref.astype(np.int16)
    changed = np.any(d != 0, axis=-1)
    maximum = int(np.max(np.abs(d)))
    inner = int(changed[1:-1].sum())
    mismatch = None
    if intended is not None:
        if intended.shape != ref.shape or intended.dtype.kind != "f" or not np.isfinite(intended).all():
            raise ValueError("Expected finite normalized floating-point delta with RGB shape")
        predicted = np.rint(np.clip(ref.astype(np.float64)/255 + intended, 0, 1)*255).astype(np.uint8)
        mismatch = int(np.any(predicted != received, axis=-1).sum())
    return {
        "LinfPixel": maximum, "ChangedPixels": int(changed.sum()),
        "ChangedInteriorPixels": inner, "InputMSE": float(np.mean((d.astype(np.float64)/255)**2)),
        "BudgetOK": maximum <= epsilon, "AnchorsOnlyOK": not anchors_only or inner == 0,
        "QuantizationMismatchPixels": mismatch,
        "QuantizationStatus": "not_checked" if mismatch is None else ("match" if mismatch == 0 else "mismatch"),
    }


def feature_distance(ref, candidate):
    if ref.shape != candidate.shape or ref.ndim != 4 or ref.shape[0] != 20:
        raise ValueError("Expected matching [20,T,H,W] VAE condition archives")
    if not np.isfinite(ref).all() or not np.isfinite(candidate).all():
        raise ValueError("Nonfinite VAE condition")
    a, b = ref[4:].astype(np.float64), candidate[4:].astype(np.float64)
    return {
        "Dy": float(np.sum((b-a)**2)/(np.sum(a*a)+1e-12)),
        "MaskUnchanged": bool(np.array_equal(ref[:4], candidate[:4])),
    }


def attention_metrics(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if len(report) != 1:
        raise ValueError("Expected one decode per attention report")
    r = report[0]
    if not r["image_calls"] or not r["self_calls"]:
        raise ValueError("Incomplete attention report")
    return {
        "FirstLogit": float(r["image_mean"]["first_mean_logit"]),
        "LastLogit": float(r["image_mean"]["last_mean_logit"]),
        "ImageLogit": float(r["image_mean"]["mean_logit"]),
        "SelfLogit": float(r["self_mean"]["mean_logit"]),
        "ImageOutputRMS": float(r["image_mean"]["output_rms"]),
        "Y_RMS": float(r["y_latent_rms"]),
    }


def saved_video_metrics(path, ref, nets, device):
    # Reuse the existing post-save evaluation's RGB MP4 loader.
    from evaluate_saved_attack_videos import load_video
    import torch
    rec = load_video(path)
    psnr, alex, vgg = [], [], []
    with torch.inference_mode():
        for a, b in zip(ref, rec):
            mse = np.mean((a.astype(np.float64)-b)**2)
            psnr.append(10*math.log10(255**2/mse) if mse else math.inf)
            ta, tb = [torch.from_numpy(x.copy()).permute(2,0,1)[None].float().to(device)/127.5-1
                      for x in (a,b)]
            alex.append(float(nets["alex"](tb, ta).mean()))
            vgg.append(float(nets["vgg"](tb, ta).mean()))
    return {"MP4_PSNR": float(np.mean(psnr)), "MP4_AlexLPIPS": float(np.mean(alex)),
            "MP4_VGGLPIPS": float(np.mean(vgg))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--score-mp4", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.out.exists():
        p.error("output directory already exists; select a new one")
    source = Path(cfg["source_yuv"])
    root = Path(cfg["artifact_root"])
    gops = cfg["gops"]
    if not gops or len(set(gops)) != len(gops) or any(type(g) is not int or g < 0 for g in gops):
        p.error("gops must be distinct nonnegative integers")
    eps = cfg["epsilon_pixel"]
    if type(eps) is not int or not 0 <= eps <= 255:
        p.error("invalid pixel budget")
    if not source.is_file():
        p.error(f"missing source: {source}")
    nets = None
    if args.score_mp4:
        import torch
        import lpips
        from torchvision.models import AlexNet_Weights, VGG16_Weights
        for weights in (AlexNet_Weights.IMAGENET1K_V1, VGG16_Weights.IMAGENET1K_V1):
            checkpoint = Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/",1)[-1]
            if not checkpoint.is_file():
                p.error(f"LPIPS backbone not cached; no download attempted: {checkpoint}")
        nets = {n: lpips.LPIPS(net=n, version="0.1").eval().to(args.device) for n in ("alex","vgg")}
    args.out.mkdir(parents=True)
    rows, evidence = [], []
    for g in gops:
        ref = source_frames(source, g)
        def artifact(group, filename):
            template = cfg.get("paths", {}).get(group, {}).get(filename)
            return Path(template.format(gop=g, sequence=cfg["sequence"])) if template else root/group/f"gop{g}"/filename
        clean_y = artifact("clean", "y.npy")
        for group in GROUPS:
            row = {"Sequence": cfg["sequence"], "GOP": g, "Group": group}
            missing, hashes = [], {}
            def available(path, name):
                if not path.is_file():
                    missing.append(name)
                    return False
                hashes[name] = digest(path)
                return True
            received = artifact(group, "input_rgb.npy")
            delta = artifact(group, "delta.npy")
            if available(received, "input_rgb"):
                intended = np.load(delta, allow_pickle=False) if group != "clean" and available(delta, "delta") else None
                row.update(audit_pixels(ref, np.load(received, allow_pickle=False), 0 if group == "clean" else eps, intended))
            y = artifact(group, "y.npy")
            if available(y, "y") and available(clean_y, "clean_y"):
                row.update(feature_distance(np.load(clean_y, allow_pickle=False), np.load(y, allow_pickle=False)))
            att = artifact(group, "attention.json")
            if available(att, "attention"):
                row.update(attention_metrics(att))
            metrics = artifact(group, "metrics.json")
            if available(metrics, "metrics"):
                m = json.loads(metrics.read_text(encoding="utf-8-sig"))
                row.update({"NativePSNR": m["PSNR_dB"], "NativeAlexLPIPS": m["LPIPS"], "BPP": m["BPP"]})
            video = artifact(group, "reconstructed.mp4")
            if available(video, "mp4") and nets is not None:
                row.update(saved_video_metrics(video, ref, nets, args.device))
            row["Status"] = "partial" if missing else "artifacts_present"
            row["Missing"] = ";".join(missing)
            rows.append(row)
            evidence.append({"GOP": g, "Group": group, "files_sha256": hashes})
    columns = [
        "Sequence", "GOP", "Group", "Status", "Missing", "LinfPixel",
        "ChangedPixels", "ChangedInteriorPixels", "InputMSE", "BudgetOK",
        "AnchorsOnlyOK", "QuantizationMismatchPixels", "QuantizationStatus",
        "Dy", "MaskUnchanged", "FirstLogit", "LastLogit", "ImageLogit",
        "SelfLogit", "ImageOutputRMS", "Y_RMS", "NativePSNR", "NativeAlexLPIPS",
        "BPP", "MP4_PSNR", "MP4_AlexLPIPS", "MP4_VGGLPIPS",
    ]
    with (args.out/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    (args.out/"provenance.json").write_text(json.dumps({
        "config": cfg, "source_sha256": digest(source), "artifacts": evidence,
        "scope": "saved artifacts only; archive provenance is not proof of encoder ingestion",
    }, indent=2), encoding="utf-8")
    print(f"{len(rows)} planned rows; {sum(r['Status']=='artifacts_present' for r in rows)} with all artifacts; {args.out}")


if __name__ == "__main__":
    main()
