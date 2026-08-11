# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
PCA visualization of V-JEPA dense features for a given video.

Each frame is duplicated to match tubelet_size=2, then passed through the
V-JEPA encoder.  Patch-level features (768-d) are reduced to 3-d via PCA,
mapped to RGB, upsampled back to the original resolution, and written as a
new video showing what the model "sees".
"""

import os
import sys

import cv2
import numpy as np
import torch
from decord import VideoReader
from sklearn.decomposition import PCA

# Make sure the project root is on sys.path so that `src.*` imports work
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import src.datasets.utils.video.transforms as video_transforms
import src.datasets.utils.video.volume_transforms as volume_transforms
from src.models.vision_transformer import vit_base

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = os.path.join(_project_root, "checkpoints", "vjepa2_1_vitb_dist_vitG_384.pt")
VIDEO_PATH = "/home/firedust/mimic/maniskill_myws/third_party/XLeVR/demos2/Replayed_OpenSafeDoor2_pd_joint_pos/OpenSafeDoor-v20/teleop/2.mp4"
OUTPUT_PATH = os.path.join(_project_root, "researches", "pca_video.mp4")

IMG_SIZE = 384            # spatial crop size (tied to checkpoint name "...384")

# Chunking — the only knobs you may want to tune
CHUNK_ORIG_FRAMES = 16    # original frames per chunk (×2 after duplication → 32 input frames)
STRIDE = 8                # sliding window stride (8 → 50% overlap with chunk_size=16)

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_pt_video_transform(img_size: int):
    """Same eval transform as the demo script."""
    short_side_size = int(256.0 / 224 * img_size)
    return video_transforms.Compose(
        [
            video_transforms.Resize(short_side_size, interpolation="bilinear"),
            video_transforms.CenterCrop(size=(img_size, img_size)),
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
        ]
    )


def load_encoder(checkpoint_path: str, img_size: int) -> torch.nn.Module:
    """Load ViT-B encoder weights from the V-JEPA checkpoint."""
    # 64 input frames (→ 32 tubelets) is the cooldown-phase training config;
    # pos_embed is freshly initialised via sincos and truncated at forward time
    # for shorter inputs, so this value just needs to be ≥ the largest chunk.
    num_input_frames = 64
    model = vit_base(img_size=(img_size, img_size), num_frames=num_input_frames)
    pretrained_dict = torch.load(checkpoint_path, weights_only=True, map_location="cpu")["encoder"]
    # Strip DataParallel / backbone prefixes
    pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k.replace("backbone.", ""): v for k, v in pretrained_dict.items()}
    msg = model.load_state_dict(pretrained_dict, strict=False)
    print(f"Encoder loaded: {msg}")
    model.cuda().eval()
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    # -- Read video ----------------------------------------------------------
    vr = VideoReader(VIDEO_PATH)
    fps = vr.get_avg_fps()
    T_orig = len(vr)
    H_orig, W_orig = vr[0].shape[:2]
    print(f"Input video: {T_orig} frames, {W_orig}x{H_orig}, {fps:.2f} fps")

    all_frames = vr.get_batch(list(range(T_orig))).asnumpy()  # (T_orig, H, W, 3)

    # -- Load model & transform ----------------------------------------------
    model = load_encoder(CHECKPOINT_PATH, IMG_SIZE)
    transform = build_pt_video_transform(IMG_SIZE)

    # Architecture constants derived from the loaded model
    patch_size = model.patch_size
    embed_dim = model.embed_dim
    grid_size = IMG_SIZE // patch_size  # 24

    # -- Extract patch features with overlapping chunks -----------------------
    # Each original frame is duplicated to form a tubelet of 2 identical
    # frames, so 2 input frames → 1 temporal position → grid_size² spatial tokens.
    # Chunks overlap by 50% (stride=8, chunk_size=16); overlapping frames
    # are averaged to preserve temporal continuity across chunk boundaries.

    feature_accum = np.zeros((T_orig, grid_size, grid_size, embed_dim), dtype=np.float32)
    weight_accum = np.zeros(T_orig, dtype=np.int32)

    for start in range(0, T_orig, STRIDE):
        end = min(start + CHUNK_ORIG_FRAMES, T_orig)
        chunk = all_frames[start:end]  # (K, H_orig, W_orig, 3)
        K = end - start

        # Duplicate every frame: [f0,f0, f1,f1, ..., fK,fK]
        duplicated = np.repeat(chunk, 2, axis=0)  # (2K, H_orig, W_orig, 3)

        # Convert to (T, C, H, W) torch tensor
        video_tensor = torch.from_numpy(duplicated).permute(0, 3, 1, 2)  # (2K, C, H_orig, W_orig)

        # Apply transforms (Resize → CenterCrop → ClipToTensor → Normalize)
        transformed = transform(video_tensor)  # (C, 2K, IMG_SIZE, IMG_SIZE)

        # Add batch dimension → (B=1, C, T, H, W)
        transformed = transformed.unsqueeze(0).cuda()

        with torch.no_grad():
            features = model(transformed)  # (1, K*576, 768)

        features_np = features.squeeze(0).cpu().numpy()  # (K*576, 768)
        features_spatial = features_np.reshape(K, grid_size, grid_size, embed_dim)  # (K, 24, 24, 768)

        # Accumulate: overlapping frames get higher weight, averaged later
        feature_accum[start:end] += features_spatial
        weight_accum[start:end] += 1

        print(f"  Chunk [{start}:{end}] — {K} frames, weight range [{weight_accum[start:end].min()}, {weight_accum[start:end].max()}]")

    # Average overlapping regions
    all_features = feature_accum / weight_accum[:, None, None, None]  # (T_orig, 24, 24, 768)
    T_out, H_p, W_p, D = all_features.shape

    # -- PCA to 3 components -------------------------------------------------
    features_flat = all_features.reshape(-1, D)  # (T_orig * 24 * 24, 768)
    print(f"Fitting PCA on {features_flat.shape[0]} patch tokens...")
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(features_flat)  # (N, 3)
    print(f"PCA explained variance: {pca.explained_variance_ratio_}")

    # Normalize each channel to [0, 255]
    pca_min = pca_result.min(axis=0, keepdims=True)
    pca_max = pca_result.max(axis=0, keepdims=True)
    pca_norm = (pca_result - pca_min) / (pca_max - pca_min + 1e-8)
    pca_norm = (pca_norm * 255).astype(np.uint8)

    # Reshape to (T, 24, 24, 3) RGB frames
    pca_frames = pca_norm.reshape(T_out, H_p, W_p, 3)

    # -- Write output video --------------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (W_orig, H_orig))
    print(f"Writing PCA video ({T_out} frames) to {OUTPUT_PATH} ...")

    for i in range(T_out):
        frame = pca_frames[i]  # (24, 24, 3) RGB
        # Upsample low-res PCA map to original resolution
        frame_up = cv2.resize(frame, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR)
        # RGB → BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame_up, cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    print("Done!")


if __name__ == "__main__":
    main()
