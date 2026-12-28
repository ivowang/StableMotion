"""Adaptive ensemble strategy shared by SIR and RSC."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def adaptive_ensemble(images, warp_masks, edge_width=20, mask_threshold=240):
    """Fuse uint8 images [N,H,W,C] and warped validity masks [N,H,W].

    Return the fused image and the Boolean mask selecting the median.
    A zero in any warped mask or a pixel in the border selects the minimum.
    """
    if images.ndim != 4 or not len(images) or images.shape[:3] != warp_masks.shape:
        raise ValueError("Expected images [N,H,W,C] and matching masks [N,H,W], N >= 1")
    if images.dtype != np.uint8 or warp_masks.dtype != np.uint8:
        raise ValueError("Expected uint8 images and masks on the 0-255 scale")
    _, height, width, _ = images.shape
    if not 0 <= edge_width <= min(height, width) // 2:
        raise ValueError(f"Invalid edge width {edge_width} for {height}x{width}")

    m_warp = np.all(warp_masks > mask_threshold, axis=0)
    m_edge = np.zeros((height, width), dtype=bool)
    m_edge[edge_width:height - edge_width, edge_width:width - edge_width] = True
    m_aes = m_warp & m_edge
    # Reduce over samples, independently for each color channel.
    median = np.median(images, axis=0).astype(np.uint8)
    return np.where(m_aes[..., None], median, images.min(axis=0)), m_aes


def _read_png(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def ensemble_from_disk(samples, output_dir):
    """Recompute AES from matched PNGs and their per-sample M_warp PNGs."""
    frames = sorted(p.name for p in samples[0].glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No PNG images under {samples[0]}")
    for sample in samples:
        if output_dir.resolve() in (sample.resolve(), (sample / "M_warp").resolve()):
            raise ValueError("Choose an output directory separate from the samples and masks")
        if sorted(p.name for p in sample.glob("*.png")) != frames:
            raise ValueError(f"Sample filenames differ in {sample}")
        for name in frames:
            mask = sample / "M_warp" / name
            if not mask.is_file():
                raise FileNotFoundError(mask)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in frames:
        images = np.stack([_read_png(p / name, "RGB") for p in samples])
        masks = np.stack([_read_png(p / "M_warp" / name, "L") for p in samples])
        result, _ = adaptive_ensemble(images, masks)
        Image.fromarray(result).save(output_dir / name)


def main():
    parser = argparse.ArgumentParser(description=ensemble_from_disk.__doc__)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ensemble_from_disk(args.samples, args.output_dir)


if __name__ == "__main__":
    main()
