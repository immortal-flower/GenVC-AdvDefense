"""Multi-time Wan velocity attack on first/last RGB frames.

Two-stage vector-Jacobian products propagate the exact condition gradient
back to pixels without retaining VAE/CLIP and DiT graphs simultaneously.
Reference compression is evaluated afterwards, not differentiated through.
An optional full-GOP VAE perturbation can initialize the attack, producing a
joint VAE-target plus Wan-condition perturbation. This remains a reduced-
resolution RF-state surrogate, not differentiation through codebook search.
"""
import argparse
from contextlib import contextmanager, nullcontext
from time import perf_counter
import gc
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from accelerate import dispatch_model, infer_auto_device_map

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_flf2v_experiment import load_yuv420_frames, resize_frames, compress_boundary_frame
from sde_rf_wan.wan_flf2v_wrapper import WanFLF2VWrapper
from probe_wan_condition_grad import checkpoint_blocks
import wan.modules.model as wan_attention_model


def cartesian_mean_logit(q, k):
    """Exact mean of all pre-softmax QK logits without an O(tokens²) matrix."""
    q_mean = q.mean(dim=1, dtype=torch.float32)
    k_mean = k.mean(dim=1, dtype=torch.float32)
    return ((q_mean * k_mean).sum(dim=-1) / q.shape[-1] ** .5).mean()


class _BlockOutputs(torch.autograd.Function):
    """Wait for downstream gradients before replaying a block's logit branches."""

    @staticmethod
    def forward(ctx, hidden, image, video):
        ctx.set_materialize_grads(False)
        return hidden, image, video

    @staticmethod
    def backward(ctx, hidden_grad, image_grad, video_grad):
        return hidden_grad, image_grad, video_grad


@contextmanager
def attention_objective(forward, reduction_device, blocks):
    """Keep the same differentiable logit operations active through recomputation."""
    original = wan_attention_model.flash_attention
    image, video = [], []
    collecting = True
    handles = []
    grouped = 0

    def group_outputs(module, inputs, hidden):
        nonlocal grouped
        if not collecting:
            return
        if len(image) != grouped + 1 or len(video) != grouped + 1:
            raise RuntimeError(f'Expected one image and self attention pair in block {grouped}')
        hidden, image[-1], video[-1] = _BlockOutputs.apply(hidden, image[-1], video[-1])
        grouped += 1
        return hidden

    def measured(*args, **kw):
        q = kw.get('q', args[0] if len(args) > 0 else None)
        k = kw.get('k', args[1] if len(args) > 1 else None)
        if q is not None and k is not None and q.ndim == k.ndim == 4:
            if 'window_size' in kw and q.shape[1] == k.shape[1]:
                logit = cartesian_mean_logit(q, k)
                if collecting:
                    video.append(logit)
            elif k.shape[1] == 514 and kw.get('k_lens') is None:
                logit = cartesian_mean_logit(q, k)
                if collecting:
                    image.append(logit)
        return original(*args, **kw)
    wan_attention_model.flash_attention = measured
    try:
        for block in blocks:
            handles.append(block.register_forward_hook(group_outputs))
        forward()
        # Checkpoint replay must compute the logits too, but only the original
        # forward contributes observations to the objective.
        collecting = False
        if not image or not video:
            raise RuntimeError(f'Missing FLF2V attention observations: image={len(image)}, self={len(video)}')
        image_mean = torch.stack([v.to(reduction_device) for v in image]).mean()
        video_mean = torch.stack([v.to(reduction_device) for v in video]).mean()
        yield image_mean, video_mean
    finally:
        for handle in handles:
            handle.remove()
        wan_attention_model.flash_attention = original


def tensor_conditions(model, pixels, frames, branch='both'):
    """RGB [2,3,H,W] in [0,1] -> native FLF2V condition tensors."""
    first,last=(pixels*2-1).unbind(0)
    h,w=first.shape[-2:];lh,lw=h//8,w//8
    clip=model.clip.visual([first[:,None],last[:,None]]) if branch in ['both','clip'] else None
    y=None
    if branch in ['both','vae']:
        video=torch.cat([first[:,None],first.new_zeros(3,frames-2,h,w),last[:,None]],dim=1)
        latent=model.vae.encode([video])[0]
        mask=torch.ones(1,frames,lh,lw,device=pixels.device)
        mask[:,1:-1]=0
        mask=torch.cat([mask[:,:1].repeat_interleave(4,dim=1),mask[:,1:]],dim=1)
        mask=mask.view(1,(frames+3)//4,4,lh,lw).transpose(1,2)[0]
        y=torch.cat([mask,latent],dim=0)
    return dict(y=y,clip_fea=clip)


@torch.enable_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--wan_ckpt',default='exp_flf2v/Wan2.1-FLF2V-14B-720P')
    p.add_argument('--output',default='exp_flf2v/attack_assets/jockey_wan_boundary_eps2.npz')
    p.add_argument('--height',type=int,default=128);p.add_argument('--width',type=int,default=224)
    p.add_argument('--source_height',type=int,default=720);p.add_argument('--source_width',type=int,default=1280)
    p.add_argument('--frames',type=int,default=33);p.add_argument('--source_frames',type=int,default=33)
    p.add_argument('--start_gop',type=int,default=0)
    p.add_argument('--steps',type=int,default=8);p.add_argument('--epsilon',type=float,default=2)
    p.add_argument('--objective',choices=['velocity','two','three'],default='velocity')
    p.add_argument('--beta',type=float,default=1.0)
    p.add_argument('--alpha',type=float,default=0.5)
    p.add_argument('--times',type=float,nargs='+',default=[0.25,0.5,0.75])
    p.add_argument('--initial_attack_file',default=None,
                   help='Optional HWC/FHWC VAE perturbation to preserve on the full GOP')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gpu0_memory',default='20GiB');p.add_argument('--gpu1_memory',default='20GiB')
    p.add_argument('--resolution_batch', choices=['smoke', 'formal'],
                   help='Run the two/three objective resolution sweep in one process')
    p.add_argument('--batch_dir', type=str)
    a=p.parse_args()
    if a.resolution_batch:
        if not a.batch_dir or a.initial_attack_file:
            p.error('Resolution batch requires --batch_dir and clean initialization')
        a.steps = 1 if a.resolution_batch == 'smoke' else 8
    elif a.batch_dir:
        p.error('--batch_dir requires --resolution_batch')
    if (a.height%16 or a.width%16 or (a.frames-1)%4 or a.frames<5
            or a.source_frames<a.frames or a.steps<1 or a.epsilon<=0
            or a.alpha<=0 or a.beta<0 or a.start_gop<0 or not a.times or any(not 0<t<1 for t in a.times)):
        p.error('Invalid dimensions or optimization parameters')
    if torch.cuda.device_count()<2:raise RuntimeError('Requires two GPUs')
    runtime = {}
    if not a.resolution_batch:
        return run_candidate(a, runtime)

    root = Path(a.batch_dir)
    root.mkdir(parents=True, exist_ok=True)
    count = 1 if a.resolution_batch == 'smoke' else 3
    tasks = []
    for gop in range(a.start_gop, a.start_gop + count):
        for height, width in [(128, 224), (192, 336), (256, 448)]:
            for objective in ('two', 'three'):
                name = f'gop{gop}_h{height}_w{width}_{objective}'
                job = argparse.Namespace(**vars(a))
                job.height, job.width = height, width
                job.start_gop, job.objective = gop, objective
                job.output = str(root / (name + '.npz'))
                tasks.append(job)
    for i, job in enumerate(tasks, 1):
        path = Path(job.output)
        print(f'[{i}/{len(tasks)}] {path.stem} steps={job.steps}', flush=True)
        receipt = path.with_suffix('.json')
        if receipt.exists():
            record = json.loads(receipt.read_text(encoding='utf-8'))
            if any(record.get(k) != v for k, v in vars(job).items()):
                raise ValueError(f'Configuration differs, choose a fresh --batch_dir: {receipt}')
            if record.get('status') == 'completed' and path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    delta = saved['delta']
                    if delta.shape != (job.source_frames, job.source_height, job.source_width, 3):
                        raise ValueError(f'Unexpected candidate shape: {path}')
                    del delta
                print('Already completed, skipping.', flush=True)
                continue
        elif path.exists():
            raise FileExistsError(f'Missing matching report: {path}')
        run_candidate(job, runtime)
        gc.collect()
        torch.cuda.empty_cache()
    print(f'Completed {len(tasks)} candidates in {root}', flush=True)


def load_runtime(a):
    started = perf_counter()
    print('Loading shared Wan model and empty prompt once...', flush=True)
    model=WanFLF2VWrapper(a.wan_ckpt);model.load('cpu',torch.bfloat16)
    model.device=torch.device('cuda:1')
    with torch.no_grad():
        model.text_encoder.model.to('cuda:1')
        embeds=[u.cpu() for u in model.encode_prompt('')['prompt_embeds']]
        model.text_encoder.model.to('cpu')
    gc.collect();torch.cuda.empty_cache()
    checkpoint_blocks(model.model)
    # Leave extra headroom on the input GPU during multi-block backward.
    gpu0_budget = '16GiB' if a.resolution_batch and a.gpu0_memory == '20GiB' else a.gpu0_memory
    mapping=infer_auto_device_map(
        model.model,
        max_memory={0:gpu0_budget,1:a.gpu1_memory},
        no_split_module_classes=['WanAttentionBlock'],
    )
    if any(v not in [0,1,'cuda:0','cuda:1'] for v in mapping.values()):raise RuntimeError(f'Non-GPU DiT mapping: {mapping}')
    model.model=dispatch_model(model.model,device_map=mapping)
    model.device=torch.device('cuda:0')
    model.model.requires_grad_(False)
    model.vae.model.to('cuda:1').requires_grad_(False)
    model.clip.model.to('cuda:1').requires_grad_(False)
    print(f'Shared model ready in {perf_counter() - started:.1f}s', flush=True)
    return dict(model=model, embeds=[u.to('cuda:0') for u in embeds], gpu0_budget=gpu0_budget,
                device_map={k: str(v) for k, v in mapping.items()})


def run_candidate(a, runtime):
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    report=vars(a)|dict(status='started',scope='joint full-GOP initialization plus frozen-Wan multi-time boundary surrogate',
                        reference_codec_in_optimization=False,history=[])
    def save():
        tmp = out.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
        tmp.replace(out.with_suffix('.json'))
    def record_peaks():
        report['gpu_peak_MiB'] = {
            str(device): dict(
                allocated=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                reserved=round(torch.cuda.max_memory_reserved(device) / 2**20, 1))
            for device in (0, 1)
        }
        print('PyTorch GPU peaks (MiB):', report['gpu_peak_MiB'], flush=True)

    for device in (0, 1):
        torch.cuda.reset_peak_memory_stats(device)
    report['includes_model_loading'] = not runtime
    save()
    try:
        source=resize_frames(load_yuv420_frames(a.data,a.source_frames,start_frame=a.start_gop*(a.source_frames-1)),a.source_width,a.source_height)
        if len(source)!=a.source_frames:raise ValueError('Not enough source frames')
        indices=np.linspace(0,a.source_frames-1,a.frames).round().astype(int).tolist()
        report['source_frame_indices']=indices
        small=resize_frames([source[i] for i in indices],a.width,a.height)
        original=torch.from_numpy(np.stack([np.asarray(small[0]),np.asarray(small[-1])]).copy()).permute(0,3,1,2).float()/255
        if not runtime:
            runtime.update(load_runtime(a))
        model = runtime['model']
        embeds = runtime['embeds']
        report['device_map'] = runtime['device_map']
        report['effective_gpu0_memory'] = runtime['gpu0_budget']
        report['cpu_saved_tensors'] = bool(a.resolution_batch and a.height >= 192)
        report['encoder_cpu_saved_tensors'] = report['cpu_saved_tensors']
        print(f"VAE/CLIP saved tensors on CPU: {report['encoder_cpu_saved_tensors']}", flush=True)
        print(f"GPU0 weight budget={runtime['gpu0_budget']}, CPU saved tensors={report['cpu_saved_tensors']}", flush=True)
        save()
        model.device = torch.device('cuda:1')
        try:
            with torch.no_grad():
                clean_latent = model.encode_video(small, a.height, a.width).cpu()
                base = tensor_conditions(model, original.to('cuda:1'), a.frames)
                base = {k: v.cpu() for k, v in base.items()}
        finally:
            model.device = torch.device('cuda:0')
        original=original.to('cuda:1')
        gen=torch.Generator(device='cpu').manual_seed(a.seed)
        noise=torch.randn(clean_latent.shape,generator=gen)
        states=[]
        with torch.no_grad():
            base_gpu={k:v.to('cuda:0') for k,v in base.items()}
            for time_value in a.times:
                x_t=((1-time_value)*clean_latent+time_value*noise).to('cuda:0')
                baseline=model.predict_velocity(x_t,time_value,embeds,base_gpu)
                states.append((time_value,x_t,baseline))
            del base_gpu
        torch.manual_seed(a.seed)
        eps=a.epsilon/255;alpha=a.alpha/255
        initial_full=None
        if a.initial_attack_file:
            with np.load(a.initial_attack_file,allow_pickle=False) as saved:
                initial_full=saved['delta'].astype(np.float32)
            expected=(a.source_frames,a.source_height,a.source_width,3)
            if initial_full.shape==(a.source_height,a.source_width,3):
                initial_full=np.repeat(initial_full[None],a.source_frames,axis=0)
            if initial_full.shape!=expected:
                raise ValueError(f'Initial perturbation shape {initial_full.shape} != {expected}')
            if not np.isfinite(initial_full).all() or np.abs(initial_full).max()>eps+1e-6:
                raise ValueError('Initial perturbation is invalid or exceeds epsilon')
            boundary=np.stack([initial_full[0],initial_full[-1]])
            boundary=torch.from_numpy(boundary).permute(0,3,1,2).to('cuda:1')
            delta=F.interpolate(boundary,size=(a.height,a.width),mode='bilinear',align_corners=False).clamp(-eps,eps)
            report['initialization']='full-GOP saved VAE perturbation'
        else:
            delta=torch.empty_like(original).uniform_(-eps,eps)
            report['initialization']='random boundary perturbation; middle frames remain clean'
        initial=delta.clone()
        @torch.no_grad()
        def evaluate(pixels):
            cond=tensor_conditions(model,pixels,a.frames)
            per_time={}
            for time_value,x_t,baseline in states:
                velocity=model.predict_velocity(x_t,time_value,embeds,cond)
                per_time[str(time_value)]=float((velocity-baseline).square().mean())
            return dict(mean=float(np.mean(list(per_time.values()))),per_time=per_time)
        report['initial_velocity_shift_MSE']=evaluate(((original+initial).clamp(0,1)*255).round()/255)
        for step in range(a.steps):
            pixels=(original+delta).clamp(0,1)
            with torch.no_grad():cond=tensor_conditions(model,pixels,a.frames)
            gy_total=torch.zeros_like(cond['y'],device='cuda:1')
            gclip_total=torch.zeros_like(cond['clip_fea'],device='cuda:1')
            time_losses={}
            for time_value,x_t,baseline in states:
                y=cond['y'].detach().to('cuda:0').requires_grad_(True)
                clip=cond['clip_fea'].detach().to('cuda:0').requires_grad_(True)
                if a.objective == 'velocity':
                    velocity=model.predict_velocity_with_grad(x_t,time_value,embeds,dict(y=y,clip_fea=clip))
                    loss=(velocity-baseline).square().mean()/len(states)
                    gy,gclip=torch.autograd.grad(loss,(y,clip))
                else:
                    def forward_with_saved_inputs():
                        # The inner checkpoint hooks still control block replay.
                        # Offload the inputs retained between blocks to host RAM.
                        if report['cpu_saved_tensors']:
                            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                                return model.predict_velocity_with_grad(x_t,time_value,embeds,dict(y=y,clip_fea=clip))
                        return model.predict_velocity_with_grad(x_t,time_value,embeds,dict(y=y,clip_fea=clip))
                    with attention_objective(
                        forward_with_saved_inputs,
                        reduction_device=y.device, blocks=model.model.blocks) as (image_logit, self_logit):
                        dy=(y[4:].float()-base['y'][4:].to(y.device).float()).square().sum()/(
                            base['y'][4:].float().square().sum().to(y.device)+1e-12)
                        loss=(image_logit-self_logit+(a.beta*dy if a.objective=='three' else 0))/len(states)
                        gy,gclip=torch.autograd.grad(loss,(y,clip))
                time_losses[str(time_value)]=float(loss.detach()*len(states))
                gy_total+=gy.detach().to('cuda:1')
                gclip_total+=gclip.detach().to('cuda:1')
                if a.objective == 'velocity': del velocity
                else: del image_logit,self_logit,dy
                del loss,y,clip,gy,gclip
            del cond
            # Rebuild each smaller encoder graph separately and apply its VJP.
            leaf=pixels.detach().requires_grad_(True)
            # The encoder graphs are built outside DiT checkpointing. Keep their
            # saved activations in host RAM until each backward op needs them.
            saved_context = (torch.autograd.graph.save_on_cpu
                             if report['encoder_cpu_saved_tensors'] else nullcontext)
            with saved_context():
                vae_cond=tensor_conditions(model,leaf,a.frames,'vae')['y']
            g_vae,=torch.autograd.grad(vae_cond,leaf,grad_outputs=gy_total)
            del vae_cond,gy_total
            with saved_context():
                clip_cond=tensor_conditions(model,leaf,a.frames,'clip')['clip_fea']
            g_clip,=torch.autograd.grad(clip_cond,leaf,grad_outputs=gclip_total)
            grad=g_vae+g_clip
            if not torch.isfinite(grad).all() or grad.abs().max().item()==0:raise RuntimeError('Invalid/zero RGB input gradient')
            direction=1 if a.objective=='velocity' else -1
            delta=(delta+direction*alpha*grad.sign()).clamp(-eps,eps).detach()
            row=dict(step=step+1,mean_velocity_shift_MSE=float(np.mean(list(time_losses.values()))),
                     per_time_velocity_shift_MSE=time_losses,pixel_grad_max=float(grad.abs().max()),
                     vae_pixel_grad_mean=float(g_vae.abs().mean()),clip_pixel_grad_mean=float(g_clip.abs().mean()))
            report['history'].append(row);save()
            print(f'Boundary PGD {step+1}/{a.steps}: {json.dumps(row)}',flush=True)
            del leaf,clip_cond,gclip_total,g_vae,g_clip,grad,pixels
        report['optimized_velocity_shift_MSE']=evaluate(((original+delta).clamp(0,1)*255).round()/255)
        with torch.no_grad():lifted=F.interpolate(delta,size=(a.source_height,a.source_width),mode='bilinear',align_corners=False).permute(0,2,3,1).cpu().numpy()
        # Preserve the optional VAE attack on middle frames, then replace its
        # two boundary slices with the multi-time Wan-optimized perturbation.
        full_delta=(initial_full.copy() if initial_full is not None else
                    np.zeros((a.source_frames,a.source_height,a.source_width,3),np.float32))
        full_delta[0]=lifted[0];full_delta[-1]=lifted[1]
        native_all=np.stack([np.asarray(frame) for frame in source]).astype(np.float32)/255
        quantized_all=np.floor(np.clip(native_all+full_delta,0,1)*255+0.5)/255
        actual=quantized_all-native_all
        report['input_PSNR_dB']=float(-10*np.log10(max(float(np.mean(actual**2)),1e-12)))
        report['measured_Linf_pixel']=float(np.abs(actual).max()*255)
        boundary_actual=actual[[0,-1]]
        report['boundary_input_PSNR_dB']=float(-10*np.log10(max(float(np.mean(boundary_actual**2)),1e-12)))
        quantized=quantized_all[[0,-1]]
        previews=out.parent/(out.stem+'_input_png');previews.mkdir(parents=True,exist_ok=True)
        attacked=[Image.fromarray(np.rint(f*255).astype(np.uint8)) for f in quantized]
        for n,f in enumerate([0,a.source_frames-1]):
            source[f].save(previews/f'frame{f:02d}_original.png');attacked[n].save(previews/f'frame{f:02d}_attacked.png')
        # True entropy coding is a post-optimization transfer test, not a
        # straight-through claim of differentiating discrete compression.
        codec_clean=[];codec_adv=[];codec_stats=[]
        for clean,adv in zip([source[0],source[-1]],attacked):
            c,cb=compress_boundary_frame(clean,ref_codec='compressai',ref_quality=4)
            d,db=compress_boundary_frame(adv,ref_codec='compressai',ref_quality=4)
            codec_clean.append(c);codec_adv.append(d)
            codec_stats.append(dict(clean_bytes=cb,attacked_bytes=db))
        def pair_tensor(pair):
            return torch.from_numpy(np.stack([np.asarray(f) for f in resize_frames(pair,a.width,a.height)]).copy()).permute(0,3,1,2).float().to('cuda:1')/255
        with torch.no_grad():
            cc=tensor_conditions(model,pair_tensor(codec_clean),a.frames)
            ac=tensor_conditions(model,pair_tensor(codec_adv),a.frames)
            codec_per_time={}
            for time_value,x_t,_ in states:
                vc=model.predict_velocity(x_t,time_value,embeds,cc)
                va=model.predict_velocity(x_t,time_value,embeds,ac)
                codec_per_time[str(time_value)]=float((va-vc).square().mean())
            report['after_real_codec_velocity_shift_MSE']=dict(
                mean=float(np.mean(list(codec_per_time.values()))),per_time=codec_per_time)
        report['reference_codec_bytes']=codec_stats
        report['status']='completed';report['lossless_input_png_dir']=str(previews)
        tmp = out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, delta=full_delta)
        tmp.replace(out)
        record_peaks()
        save()
        print(f'Saved {out}; {json.dumps({k:v for k,v in report.items() if k!="history"})}',flush=True)
    except Exception as e:
        report['status']='failed';report['error']=str(e)
        record_peaks()
        save()
        raise


if __name__=='__main__':main()
