"""Data ingestion, physics harmonization, leakage verification, and sharded caching."""

from panorgan.data.cache_loader import (
    BalancedModalityBatchSampler,
    PanOrganShardDataset,
    ShardCacheManager,
)
from panorgan.data.harmonizer import (
    build_25d_slab,
    build_meta_vector,
    compute_modality_saliency,
    harmonize_ct_slice,
    harmonize_mri_slice,
    harmonize_projection_2d,
    harmonize_ultrasound_2d,
    resize_with_aspect_pad,
)
from panorgan.data.shard_builder import (
    PatientLeakageError,
    build_patient_splits,
    verify_zero_patient_overlap,
    write_dataset_shards,
)

__all__ = [
    "BalancedModalityBatchSampler",
    "PanOrganShardDataset",
    "PatientLeakageError",
    "ShardCacheManager",
    "build_25d_slab",
    "build_meta_vector",
    "build_patient_splits",
    "compute_modality_saliency",
    "harmonize_ct_slice",
    "harmonize_mri_slice",
    "harmonize_projection_2d",
    "harmonize_ultrasound_2d",
    "resize_with_aspect_pad",
    "verify_zero_patient_overlap",
    "write_dataset_shards",
]
