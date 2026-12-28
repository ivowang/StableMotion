"""Shared inference setup and PNG output for the two StableMotion tasks."""

import argparse
from pathlib import Path

import accelerate
import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.utils.import_utils import is_xformers_available
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from stablemotion_aes import adaptive_ensemble


def parse_args(task):
    sir = task == "SIR"
    parser = argparse.ArgumentParser(description=f"StableMotion {task} inference")
    parser.add_argument("--num", type=int, default=1, help="denoising steps per sample")
    parser.add_argument("--ensemble-size", type=int, default=2, help="independent samples per image")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-2")
    parser.add_argument("--checkpoint", default="../Checkpoint-SIR" if sir else "checkpoint-60000")
    parser.add_argument("--data-dir", type=Path, default="DIR-D/testing" if sir else "Real_RS/test")
    parser.add_argument("--output-dir", type=Path, help="fused PNG directory (default: results)")
    parser.add_argument("--samples-dir", type=Path, help="also save each sample and its warped mask")
    if not sir:
        parser.add_argument("--project_dir", help="legacy RSC results subdirectory")
    args = parser.parse_args()
    if args.num < 1 or args.ensemble_size < 1:
        parser.error("--num and --ensemble-size must be positive")
    if args.output_dir is None:
        args.output_dir = Path("results")
        if not sir and args.project_dir:
            args.output_dir /= Path(args.project_dir) / f"{Path(args.checkpoint).name}-{args.num}"
    return args


def load_pipeline(pipeline_cls, args, task):
    """Load the original task-specific components from local checkpoints."""
    sir = task == "SIR"
    device = accelerate.Accelerator().device
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", local_files_only=True)
    # Released checkpoints use the frozen base VAE. Retain support for
    # SIR checkpoints that also have a local VAE subfolder.
    vae_dir = Path(args.checkpoint) / "vae"
    if sir and vae_dir.is_dir():
        if (vae_dir / "config.json").is_file():
            vae = AutoencoderKL.from_pretrained(vae_dir, local_files_only=True)
        else:
            accelerate.load_checkpoint_in_model(vae, str(vae_dir))
    text_encoder = CLIPTextModel.from_pretrained(
        args.model, subfolder="text_encoder", local_files_only=True
    )
    unet = UNet2DConditionModel.from_pretrained(
        args.checkpoint, subfolder="unet_ema", in_channels=12 if sir else 8,
        sample_size=(48, 64) if sir else (32, 32), low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True, local_files_only=True,
    )
    scheduler = DDIMScheduler.from_pretrained(
        args.model, subfolder="scheduler", timestep_spacing="trailing", local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer", local_files_only=True)
    pipeline = pipeline_cls(
        vae=vae.eval(), text_encoder=text_encoder.eval(), unet=unet.eval(),
        tokenizer=tokenizer, scheduler=scheduler, weight_dtype=torch.float32,
        partial_fp16=False, normalized_input=True,
    ).to(device)
    if device.type == "cuda" and is_xformers_available():
        pipeline.enable_xformers_memory_efficient_attention()
    return pipeline


def _to_uint8(tensor):
    """Round normalized values to the nearest byte, as in torchvision.save_image."""
    return tensor.detach().mul(255).add_(0.5).clamp_(0, 255).to("cpu", torch.uint8).numpy()


def save_ensemble(samples, name, args):
    """Fuse (RGB, validity) tensor pairs using the same bytes as the optional PNGs."""
    images, masks = [], []
    for k, (rgb, validity) in enumerate(samples):
        image = _to_uint8(rgb.permute(1, 2, 0))
        mask = _to_uint8(validity.squeeze(0))
        images.append(image)
        masks.append(mask)
        if args.samples_dir is not None:
            folder = args.samples_dir / f"Sample_{k}"
            (folder / "M_warp").mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(folder / name)
            Image.fromarray(mask).save(folder / "M_warp" / name)
    output, _ = adaptive_ensemble(np.stack(images), np.stack(masks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(args.output_dir / name)
