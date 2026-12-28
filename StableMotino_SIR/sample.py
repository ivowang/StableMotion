"""Stitched image rectangling with a warped DIR-D validity mask per sample."""

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from recPipeline import SDRecPipeline, flow_warp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stablemotion_inference import load_pipeline, parse_args, save_ensemble


def predict(pipeline, image, mask, args):
    validity = to_tensor(mask).unsqueeze(0)
    for _ in range(args.ensemble_size):
        prediction = pipeline(image, mask, denosing_steps=args.num, show_progress_bar=False)
        flow = prediction.flow_np.unsqueeze(0)
        # Use the same flow as the RGB output, with zero validity outside the input.
        warped_mask = flow_warp(validity.to(flow), flow, pad="zeros", mode="bilinear")
        yield prediction.warped_img, warped_mask[0]


@torch.no_grad()
def run(pipeline, args):
    paths = sorted((args.data_dir / "input").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No input JPGs in {args.data_dir / 'input'}")
    for path in tqdm(paths):
        with Image.open(path) as image, Image.open(args.data_dir / "mask" / path.name) as mask:
            if image.size != mask.size:
                raise ValueError(f"Image and mask sizes differ for {path.name}")
            samples = predict(pipeline, image.convert("RGB"), mask.convert("L"), args)
            save_ensemble(samples, path.stem + ".png", args)


if __name__ == "__main__":
    args = parse_args("SIR")
    run(load_pipeline(SDRecPipeline, args, "SIR"), args)
