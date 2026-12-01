"""Colab-safe 20 GB rolling local-SSD shard cache, DataLoader, and balanced sampler."""

from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

try:
    import fcntl
except ImportError:
    fcntl = None

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from panorgan.data.harmonizer import build_meta_vector, compute_modality_saliency


class ShardCacheManager:
    """Maintains a bounded local-SSD LRU cache of Drive .tar shards (default cap: 20 GB).

    Prevents Colab 100 GB local SSD exhaustion while eliminating Drive FUSE I/O stalls.
    """

    def __init__(self, drive_shards_root: Path, local_cache_dir: Path, max_cache_gb: float = 20.0):
        self.drive_shards_root = Path(drive_shards_root)
        self.local_cache_dir = Path(local_cache_dir)
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_cache_gb * (1024**3))
        self._lru: OrderedDict[str, int] = OrderedDict()
        self._total_bytes = 0
        self._scan_existing()

    def _scan_existing(self) -> None:
        for f in sorted(self.local_cache_dir.rglob("*.tar"), key=lambda p: p.stat().st_mtime):
            rel = str(f.relative_to(self.local_cache_dir))
            size = f.stat().st_size
            self._lru[rel] = size
            self._total_bytes += size
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        while self._total_bytes > self.max_bytes and self._lru:
            oldest_rel, oldest_size = self._lru.popitem(last=False)
            target = self.local_cache_dir / oldest_rel
            if target.exists():
                target.unlink()
            self._total_bytes = max(0, self._total_bytes - oldest_size)

    def get_local_shard(self, shard_subdir: str, shard_file: str) -> Path:
        """Return path to locally cached shard, staging from Drive if absent.

        Thread-safe and multi-worker safe across PyTorch DataLoader processes.
        """
        rel_key = f"{shard_subdir}/{shard_file}"
        local_path = self.local_cache_dir / shard_subdir / shard_file
        src_path = self.drive_shards_root / shard_subdir / shard_file

        # 1. Fast path: file already fully cached and non-empty
        if local_path.exists() and local_path.stat().st_size > 0:
            if rel_key in self._lru:
                self._lru.move_to_end(rel_key)
            else:
                size = local_path.stat().st_size
                self._lru[rel_key] = size
                self._total_bytes += size
            return local_path

        if not src_path.exists():
            raise FileNotFoundError(f"Shard not found in Drive or cache: {src_path}")

        file_size = src_path.stat().st_size

        # Evict before copying so disk usage never spikes over cap
        while self._total_bytes + file_size > self.max_bytes and self._lru:
            oldest_rel, oldest_size = self._lru.popitem(last=False)
            target = self.local_cache_dir / oldest_rel
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass
            self._total_bytes = max(0, self._total_bytes - oldest_size)

        local_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = local_path.with_name(f"{local_path.name}.lock")

        # Multi-process file lock prevents worker race conditions in DataLoader
        lock_file = None
        if fcntl is not None:
            try:
                lock_file = open(lock_path, "w")
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except Exception:
                lock_file = None

        try:
            # Re-check under lock in case another worker just finished copying
            if local_path.exists() and local_path.stat().st_size == file_size:
                if rel_key not in self._lru:
                    self._lru[rel_key] = file_size
                    self._total_bytes += file_size
                return local_path

            # Unique PID + random nonce temp file prevents any filename collisions
            tmp_path = local_path.with_name(
                f"{local_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
            )
            try:
                shutil.copyfile(src_path, tmp_path)
                os.replace(tmp_path, local_path)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
        finally:
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()
                except Exception:
                    pass

        self._lru[rel_key] = file_size
        self._total_bytes += file_size
        return local_path

    def warmup_all_shards(self) -> int:
        """Pre-stage all Drive shards to local fast SSD before DataLoader workers start."""
        staged = 0
        if not self.drive_shards_root.exists():
            return staged
        for src_path in sorted(self.drive_shards_root.glob("*/*.tar")):
            rel = src_path.relative_to(self.drive_shards_root)
            shard_subdir = str(rel.parent)
            shard_file = rel.name
            try:
                self.get_local_shard(shard_subdir, shard_file)
                staged += 1
            except Exception as e:
                print(f"[WARN] Failed to pre-warmup shard {rel}: {e}")
        return staged

    @property
    def cached_bytes(self) -> int:
        return self._total_bytes


def apply_mnar_fov_crop(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    truncation_fraction: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Simulate Missing-Not-at-Random (MNAR) partial-FOV clinical scan truncation.

    Masks out a contiguous superior/inferior or lateral band covering `truncation_fraction`
    of the spatial field of view, returning the degraded image, aligned mask, and remaining
    center-of-mass coordinate offset.
    """
    if truncation_fraction <= 0.0:
        return image, mask, 0.5

    c, h, w = image.shape
    crop_rows = int(round(h * min(max(truncation_fraction, 0.0), 0.75)))
    if crop_rows <= 0:
        return image, mask, 0.5

    out_img = image.copy()
    out_mask = mask.copy() if mask is not None else None
    from_top = bool(rng.integers(0, 2) == 0)

    if from_top:
        out_img[:, :crop_rows, :] = 0.0
        if out_mask is not None:
            out_mask[:crop_rows, :] = 0
        kept_center = 0.5 * (crop_rows + h) / float(h)
    else:
        out_img[:, h - crop_rows :, :] = 0.0
        if out_mask is not None:
            out_mask[h - crop_rows :, :] = 0
        kept_center = 0.5 * (h - crop_rows) / float(h)

    return out_img, out_mask, float(kept_center)


class PanOrganShardDataset(Dataset):
    """Multi-modality dataset streaming samples from cached .tar shards on demand."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        cache_manager: ShardCacheManager,
        modality_map: Dict[str, int],
        target_hw: Tuple[int, int] = (256, 256),
        slab_depth: int = 5,
        augment: bool = False,
        mnar_truncation: float = 0.0,
        seed: int = 42,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.cache_manager = cache_manager
        self.modality_map = modality_map
        self.target_hw = target_hw
        self.slab_depth = slab_depth
        self.augment = augment
        self.mnar_truncation = mnar_truncation
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _read_from_shard(self, shard_path: Path, sample_id: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
        with tarfile.open(shard_path, mode="r") as tf:
            npz_file = tf.extractfile(f"{sample_id}.npz")
            json_file = tf.extractfile(f"{sample_id}.json")
            if npz_file is None or json_file is None:
                raise KeyError(f"Sample {sample_id} missing inside {shard_path}")
            npz_data = np.load(io.BytesIO(npz_file.read()))
            image = npz_data["image"].astype(np.float32)
            mask = npz_data["mask"].astype(np.int64) if "mask" in npz_data else None
            meta = json.loads(json_file.read().decode("utf-8"))
        return image, mask, meta

    def _pad_or_trim_channels(self, image: np.ndarray, is_3d: bool) -> np.ndarray:
        """Ensure 2D images have 3 channels and 2.5D slabs have `slab_depth` channels."""
        target_c = self.slab_depth if is_3d else 3
        if image.ndim == 2:
            image = image[None, :, :]
        c = image.shape[0]
        if c == target_c:
            return image
        if c == 1:
            return np.repeat(image, target_c, axis=0)
        if c > target_c:
            return image[:target_c]
        pad = np.repeat(image[-1:], target_c - c, axis=0)
        return np.concatenate([image, pad], axis=0)

    def _resize_tensor_hw(self, image: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        t_img = torch.from_numpy(image).unsqueeze(0)
        if tuple(t_img.shape[-2:]) != self.target_hw:
            t_img = torch.nn.functional.interpolate(
                t_img, size=self.target_hw, mode="bilinear", align_corners=False
            )
        out_img = t_img.squeeze(0).numpy()
        out_mask = mask
        if mask is not None and tuple(mask.shape[-2:]) != self.target_hw:
            t_m = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
            t_m = torch.nn.functional.interpolate(t_m, size=self.target_hw, mode="nearest")
            out_mask = t_m.squeeze(0).squeeze(0).numpy().astype(np.int64)
        return out_img, out_mask

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        shard_path = self.cache_manager.get_local_shard(
            str(row["shard_subdir"]), str(row["shard_file"])
        )
        image, mask, meta = self._read_from_shard(shard_path, str(row["sample_id"]))

        modality = str(meta.get("modality", row.get("modality", "CT"))).upper()
        is_3d = bool(meta.get("is_3d", modality in ("CT", "MRI")))
        image = self._pad_or_trim_channels(image, is_3d=is_3d)
        image, mask = self._resize_tensor_hw(image, mask)

        # Medical-safe augmentations (flip, intensity jitter, optional random MNAR FOV crop)
        if self.augment:
            if self.rng.random() < 0.5:
                image = np.flip(image, axis=-1).copy()
                if mask is not None:
                    mask = np.flip(mask, axis=-1).copy()
            gain = float(self.rng.uniform(0.92, 1.08))
            bias = float(self.rng.uniform(-0.04, 0.04))
            image = np.clip(image * gain + bias, 0.0, 1.0)

        kept_center_y = 0.5
        if self.mnar_truncation > 0.0:
            image, mask, kept_center_y = apply_mnar_fov_crop(
                image, mask, self.mnar_truncation, self.rng
            )

        saliency = compute_modality_saliency(image, modality=modality)
        spacing = tuple(meta.get("spacing_mm", (1.0, 1.0, 1.0)))
        mod_id = int(self.modality_map.get(modality, 0))
        meta_vec = build_meta_vector(
            modality_id=mod_id,
            num_modalities=max(len(self.modality_map), 5),
            spacing_mm=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            is_3d=is_3d,
            has_contrast=bool(meta.get("has_contrast", False)),
        )

        # Pad 2D images to slab_depth channels for homogeneous batch collation alongside is_3d flag
        if image.shape[0] < self.slab_depth:
            pad_c = self.slab_depth - image.shape[0]
            image = np.concatenate([image, np.zeros((pad_c, *image.shape[1:]), dtype=np.float32)], axis=0)

        has_mask = mask is not None
        if mask is None:
            mask = np.zeros(self.target_hw, dtype=np.int64)

        body_z = float(meta.get("body_coord_z", 0.5))
        body_coord = np.array([body_z, kept_center_y, 0.5], dtype=np.float32)
        multilabel = meta.get("multilabel")
        if multilabel is None:
            multilabel_arr = np.full(14, -1.0, dtype=np.float32)
        else:
            multilabel_arr = np.asarray(multilabel, dtype=np.float32)

        return {
            "image": torch.from_numpy(image.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "saliency": torch.from_numpy(saliency.astype(np.float32)),
            "meta_vec": torch.from_numpy(meta_vec),
            "modality_id": torch.tensor(mod_id, dtype=torch.long),
            "is_3d": torch.tensor(is_3d, dtype=torch.bool),
            "label": torch.tensor(int(meta.get("label", -1) if meta.get("label") is not None else -1), dtype=torch.long),
            "multilabel": torch.from_numpy(multilabel_arr),
            "body_coord": torch.from_numpy(body_coord),
            "dataset": str(meta.get("dataset", row.get("dataset", "unknown"))),
            "patient_id": str(meta.get("patient_id", row.get("patient_id", "unknown"))),
            "prompt": str(meta.get("prompt", "")),
        }


class BalancedModalityBatchSampler(Sampler[List[int]]):
    """Temperature-scaled dataset sampler (p_d proportional to N_d^alpha) preventing large 2D
    cohorts from drowning smaller high-value 3D/Ultrasound datasets."""

    def __init__(
        self,
        dataset_names: List[str],
        batch_size: int,
        temperature_alpha: float = 0.5,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.by_dataset: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(dataset_names):
            self.by_dataset.setdefault(name, []).append(idx)
        self.ds_keys = sorted(self.by_dataset.keys())
        self.by_dataset = {k: np.asarray(v, dtype=np.int64) for k, v in self.by_dataset.items()}

        counts = np.array([len(self.by_dataset[k]) for k in self.ds_keys], dtype=np.float64)
        weights = np.power(counts, temperature_alpha)
        self.probs = weights / np.sum(weights)
        total_len = len(dataset_names)
        self.steps_per_epoch = steps_per_epoch or max(1, total_len // max(batch_size, 1))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.steps_per_epoch):
            chosen_ds = rng.choice(self.ds_keys, size=self.batch_size, p=self.probs)
            batch: List[int] = []
            for ds in chosen_ds:
                pool = self.by_dataset[str(ds)]
                batch.append(int(pool[rng.integers(0, len(pool))]))
            yield batch
