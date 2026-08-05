from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


ensemble_size = 2
img_number = 519
threshold = 240
source_base_template = "/home/wangzhangcheng/share-60/output_randomTimesteps_wSD_checker/70000-{}/"
target_path_mix = "/home/wangzhangcheng/share-60/output_randomTimesteps_wSD_checker/70000-ensemble8/"

# Each ensemble directory is expected to contain:
#   <source_dir>/<image_name>          - warped RGB output
#   <source_dir>/M_warp/<image_name>   - warped valid-region mask
#
# M_warp follows the paper's convention: white/255 is valid and black/0 is a
# possible margin. Change this template if the masks use a different subfolder.
m_warp_path_template = "{source_dir}/M_warp/{img_name}"
corner_size = 20


def adaptive_ensemble(
    images: np.ndarray,
    warp_masks: np.ndarray,
    edge_width: int = corner_size,
    mask_threshold: int = threshold,
):
    """Combine ensemble outputs using the paper's SIR AES mask.

    Args:
        images: Array shaped [N, H, W, C].
        warp_masks: Array shaped [N, H, W]. Values above ``mask_threshold``
            denote valid pixels.
        edge_width: Width of the fixed invalid border in M_edge.
        mask_threshold: Threshold used to binarize M_warp.

    Returns:
        A tuple ``(output, m_aes)``. ``m_aes`` is True for valid pixels where
        the median ensemble is used; its complement uses the minimum ensemble.
    """
    if images.ndim != 4:
        raise ValueError(f"images must have shape [N, H, W, C], got {images.shape}")
    if warp_masks.ndim != 3:
        raise ValueError(
            f"warp_masks must have shape [N, H, W], got {warp_masks.shape}"
        )
    if images.shape[:3] != warp_masks.shape:
        raise ValueError(
            "images and warp_masks must have matching [N, H, W] shapes, "
            f"got {images.shape[:3]} and {warp_masks.shape}"
        )

    _, height, width, _ = images.shape
    if not 0 <= edge_width <= min(height, width) // 2:
        raise ValueError(
            f"edge_width must be between 0 and {min(height, width) // 2}, "
            f"got {edge_width}"
        )

    # Product of all per-sample M_warp masks: a pixel is valid only if every
    # generated sample considers it valid.
    m_warp = np.all(warp_masks > mask_threshold, axis=0)

    # M_edge uses valid-region semantics: one in the interior, zero at edges.
    m_edge = np.ones((height, width), dtype=np.bool_)
    if edge_width:
        m_edge[:edge_width, :] = False
        m_edge[-edge_width:, :] = False
        m_edge[:, :edge_width] = False
        m_edge[:, -edge_width:] = False

    # Equation (31): M_aes = M_warp * M_edge.
    m_aes = m_warp & m_edge

    image_min = np.min(images, axis=0)
    image_median = np.median(images, axis=0).astype(np.uint8)
    output = image_min.copy()
    output[m_aes] = image_median[m_aes]
    return output, m_aes


def read_image(path: Path, flags: int):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Failed to read {path}")
    return image


def main():
    target_dir = Path(target_path_mix)
    target_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(1, img_number + 1)):
        img_name = f"{i:05d}.png"
        images = []
        warp_masks = []

        for j in range(ensemble_size):
            source_dir = Path(source_base_template.format(j))
            image_path = source_dir / img_name
            m_warp_path = Path(
                m_warp_path_template.format(
                    source_dir=source_dir,
                    img_name=img_name,
                )
            )

            images.append(read_image(image_path, cv2.IMREAD_COLOR))
            warp_masks.append(read_image(m_warp_path, cv2.IMREAD_GRAYSCALE))

        output, _ = adaptive_ensemble(
            np.stack(images, axis=0),
            np.stack(warp_masks, axis=0),
        )
        if not cv2.imwrite(str(target_dir / img_name), output):
            raise OSError(f"Failed to write {target_dir / img_name}")


if __name__ == "__main__":
    main()
