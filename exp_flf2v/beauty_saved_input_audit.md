# Beauty: saved-input and condition audit

This protocol evaluates existing artifacts only, without generating new
perturbations or rerunning the completed grayscale controls.

## Definitions and hypotheses

I2V-DETACH equations (5)-(7) describe the average video-to-condition
pre-softmax logit and the negative average video-to-video logit.
The two-term group uses the paper's two conceptual terms; the three-term
group additionally tests a VAE-condition consistency term. The labels are
experiment metadata, not evidence that either optimization has been run.
For actual archived conditions the evaluator measures
Dy = squared L2 distance between the 16 VAE latent channels divided by the
clean latent squared L2 norm (plus 1e-12). The first four mask channels are
excluded and checked for equality separately. A smaller Dy means less
feature change, not necessarily less dependence on the condition.
Hypothesis: the three-term group has a smaller Dy than the two-term group;
whether reconstructed quality changes requires independent measurements.
No joint objective is optimized by this evaluator.

## Input and output

Run from the repository root. The JSON config identifies the source and
existing clean reports. For independently supplied groups, place files
under artifact_root/<group>/gop<N>/:

- input_rgb.npy: actual saved 33 x 720 x 1280 x 3 uint8 RGB tensor.
- delta.npy: independently supplied intended normalized floating RGB delta,
  optional for clean; the audit uses clipped round-to-nearest quantization.
- y.npy: actual [20,T,H,W] condition tensor including the four mask channels.
- attention.json: one decode report from measure_flf2v_attention.py.
- metrics.json and reconstructed.mp4: saved ordinary codec output.

The diagnostic runner supports optional --diagnostic-y-out for a future
single-GOP measurement; old RMS-only reports cannot recover Dy.
Archives alone do not prove they were actually ingested by the encoder;
retain original run records to establish that link.
The audit flags missing files and mismatches without inventing scores.
Native metrics and optional post-save MP4 metrics are separate columns.
Without --score-mp4, the script does not import torch or LPIPS. With it,
the normal evaluator's MP4 loader is reused; both cached LPIPS backbones
are required and no weight download is initiated for missing backbones.

The included beauty_observed_anchor_control.csv transcribes the six
previously reported control rows, not new two-term/three-term experiments.
