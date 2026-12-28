"""Rolling shutter correction with a warped all-ones mask per sample."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from recPipeline import SDRecPipeline, flow_warp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stablemotion_inference import load_pipeline, parse_args, save_ensemble


def upsample2d_flow_as(inputs, target_as, mode="bilinear", if_rate=False):
    _, _, h, w = target_as.size()
    res = F.interpolate(inputs, [h, w], mode=mode, align_corners=True)
    if if_rate:
        _, _, h_, w_ = inputs.size()
        u, v = res.chunk(2, dim=1)
        res = torch.cat([u * (w / w_), v * (h / h_)], dim=1)
    return res


def predict(pipeline, condition, rgb, args):
    # Apply the identical rescaled flow to RGB and support at the output resolution.
    # An all-ones channel measures in-bounds interpolation support, not brightness.
    rgb_and_support = torch.cat((rgb, torch.ones_like(rgb[:, :1])), dim=1)
    for _ in range(args.ensemble_size):
        prediction = pipeline(condition, denosing_steps=args.num, show_progress_bar=False)
        flow = upsample2d_flow_as(prediction.flow_np.unsqueeze(0), rgb, if_rate=True)
        warped = flow_warp(rgb_and_support, flow.to(rgb), pad="zeros", mode="bilinear")
        yield warped[0, :3], warped[0, 3:]


@torch.no_grad()
def run(pipeline, args):
    paths = sorted((args.data_dir / "npz").glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No NPZ files in {args.data_dir / 'npz'}")
    for path in tqdm(paths):
        with np.load(path) as data:
            condition = Image.fromarray(data["condition"])
        with Image.open(args.data_dir / "jpg" / (path.stem + ".jpg")) as image:
            rgb = to_tensor(image.convert("RGB")).unsqueeze(0).to(pipeline.device)
        samples = predict(pipeline, condition, rgb, args)
        save_ensemble(samples, path.stem + ".png", args)


if __name__ == "__main__":
    args = parse_args("RSC")
    run(load_pipeline(SDRecPipeline, args, "RSC"), args)
