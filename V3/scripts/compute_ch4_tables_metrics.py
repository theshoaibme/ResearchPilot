#!/usr/bin/env python3
"""Compute verified Chapter 4 table metrics (Tables 4.2, 4.3, 4.4, 4.5) from
Defence/retrain_outputs/checkpoints/best.pt on the untouched held-out test set (n=768)."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
sys.path.insert(0, str(REPO_ROOT / "V2"))
sys.path.insert(0, str(REPO_ROOT / "V2" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "V3" / "scripts"))

from panorgan.config import load_config, seed_everything
from panorgan.data import PanOrganShardDataset, ShardCacheManager
from panorgan.evaluation import ModalityConditionalConformal, TemperatureScaler
from panorgan.models import PanOrganNetV2

SHARD_ROOT = Path("/Volumes/Shoaib/PanOrgan_V3/preprocessed_shards")
MANIFEST = SHARD_ROOT / "clean_retrain_manifest.parquet"
CKPT_PATH = REPO_ROOT / "Defence" / "retrain_outputs" / "checkpoints" / "best.pt"
OUT_JSON = REPO_ROOT / "Defence" / "retrain_outputs" / "ch4_tables_metrics.json"
CFG_PATH = REPO_ROOT / "V3" / "configs" / "v3_panorgan.yaml"


def compute_seg_metrics_pair(pred_mask: np.ndarray, true_mask: np.ndarray):
    p = pred_mask.astype(bool)
    t = true_mask.astype(bool)
    inter = float((p & t).sum())
    union = float((p | t).sum())
    dice = (2.0 * inter + 1e-6) / (float(p.sum() + t.sum()) + 1e-6)
    iou = (inter + 1e-6) / (union + 1e-6)
    if not p.any() and not t.any():
        hd95 = 0.0
    elif not p.any() or not t.any():
        hd95 = float(np.hypot(*p.shape))
    else:
        p_b = p ^ binary_erosion(p)
        t_b = t ^ binary_erosion(t)
        dt_t = distance_transform_edt(~t_b)
        dt_p = distance_transform_edt(~p_b)
        dists = np.concatenate([dt_t[p_b], dt_p[t_b]])
        hd95 = float(np.percentile(dists, 95))
    return dice, iou, hd95


def compute_ece_brier(probs: np.ndarray, trues: np.ndarray, n_bins: int = 15):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == trues).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    one_hot = np.eye(probs.shape[1])[trues]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return ece, brier


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    mean = float(np.mean(vals))
    if len(vals) <= 1:
        return mean, mean, mean
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(vals)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = np.mean(vals[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def cls_summary(probs: np.ndarray, trues: np.ndarray):
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(trues, preds, labels=[0, 1, 2, 3])
    specs = []
    for k in range(4):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        specs.append(float(tn / max(tn + fp, 1)))
    ece, brier = compute_ece_brier(probs, trues)
    return {
        "auroc": float(roc_auc_score(trues, probs, multi_class="ovr", average="macro")),
        "acc_pct": float(accuracy_score(trues, preds) * 100.0),
        "macro_f1": float(f1_score(trues, preds, average="macro", zero_division=0)),
        "macro_prec": float(precision_score(trues, preds, average="macro", zero_division=0)),
        "macro_rec": float(recall_score(trues, preds, average="macro", zero_division=0)),
        "macro_spec": float(np.mean(specs)),
        "ece": ece,
        "brier": brier,
    }


def apply_mnar_truncation(img_t: torch.Tensor, frac: float) -> torch.Tensor:
    if frac <= 0.0:
        return img_t
    out = img_t.clone()
    h = out.shape[-2]
    cut = int(round(h * frac))
    if cut > 0:
        out[..., -cut:, :] = 0.0
    return out


def main():
    seed_everything(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = load_config(str(CFG_PATH))
    cfg["model"]["dropout"] = 0.45
    mod_map = {k: int(v["id"]) for k, v in cfg["modalities"].items()}
    inv_mod_map = {v: k for k, v in mod_map.items()}

    df = pd.read_parquet(MANIFEST)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    cache_mgr = ShardCacheManager(SHARD_ROOT, SHARD_ROOT, max_cache_gb=20.0)
    val_ds = PanOrganShardDataset(val_df, cache_mgr, mod_map, target_hw=(256, 256), augment=False)
    test_ds = PanOrganShardDataset(test_df, cache_mgr, mod_map, target_hw=(256, 256), augment=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = PanOrganNetV2.from_config(cfg).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1. Fit TemperatureScaler & MC2 on Val
    val_logits_l, val_labels_l, val_mods_l = [], [], []
    with torch.no_grad():
        for b in val_loader:
            out = model(b["image"].to(device), b["meta_vec"].to(device), b["is_3d"].to(device), prompts=b["prompt"])
            v = b["label"].numpy() >= 0
            val_logits_l.append(out["multiclass_logits"][v].cpu())
            val_labels_l.extend(b["label"].numpy()[v].tolist())
            val_mods_l.extend([inv_mod_map[int(m)] for m, ok in zip(b["modality_id"].tolist(), v) if ok])
    val_logits_t = torch.cat(val_logits_l, dim=0)
    val_labels_t = torch.tensor(val_labels_l, dtype=torch.long)

    temp_scaler = TemperatureScaler()
    temp_scaler.fit(val_logits_t, val_labels_t)
    val_probs_cal = temp_scaler.transform_probs(val_logits_t)
    temp_val = float(temp_scaler.temperature.item()) if hasattr(temp_scaler, "temperature") else float(temp_scaler.T.item())

    mc2 = ModalityConditionalConformal(alpha=0.10)
    mc2.fit(val_probs_cal, val_labels_t.numpy(), val_mods_l)

    # 2. Run Held-Out Test at MNAR 0%, 20%, 40%
    mnar_results = {}
    t43_records = []
    t44_df_rows = []
    test_uncal_probs, test_cal_probs, test_trues = None, None, None

    for frac in [0.0, 0.20, 0.40]:
        logits_l, trues_l, mods_l, dsets_l = [], [], [], []
        dice_vals = []
        with torch.no_grad():
            for b in test_loader:
                imgs = apply_mnar_truncation(b["image"], frac).to(device)
                out = model(imgs, b["meta_vec"].to(device), b["is_3d"].to(device), prompts=b["prompt"])
                logits_l.append(out["multiclass_logits"].cpu())
                trues_l.extend(b["label"].numpy().tolist())
                mods_l.extend([inv_mod_map[int(m)] for m in b["modality_id"].tolist()])
                dsets_l.extend(b["dataset"])

                pm = (out["seg_logits"].argmax(dim=1) > 0).cpu().numpy()
                tm = b["mask"].numpy() > 0
                has_m = b["has_mask"].numpy().astype(bool)
                for idx in np.where(has_m)[0]:
                    d, iou, hd95 = compute_seg_metrics_pair(pm[idx], tm[idx])
                    dice_vals.append(d)
                    if frac == 0.0:
                        t43_records.append({
                            "dataset": b["dataset"][idx],
                            "modality": inv_mod_map[int(b["modality_id"][idx])],
                            "dice": d,
                            "iou": iou,
                            "hd95": hd95,
                        })

        logits_t = torch.cat(logits_l, dim=0)
        trues_np = np.array(trues_l, dtype=np.int64)
        uncal_np = torch.softmax(logits_t, dim=1).numpy()
        cal_np = temp_scaler.transform_probs(logits_t)
        mc2_eval = mc2.evaluate_coverage(cal_np, trues_np, mods_l)

        if frac == 0.0:
            test_uncal_probs = uncal_np
            test_cal_probs = cal_np
            test_trues = trues_np
            psets = mc2.predict_sets(cal_np, mods_l)
            for ds, mod, y, pset in zip(dsets_l, mods_l, trues_np, psets):
                t44_df_rows.append({
                    "dataset": ds,
                    "modality": mod,
                    "covered": int(int(y) in pset),
                    "abstained": int(len(pset) != 1),
                    "set_size": len(pset),
                })

        preds = cal_np.argmax(axis=1)
        mnar_results[f"{int(frac*100)}%"] = {
            "overall_dice": float(np.mean(dice_vals)),
            "macro_f1": float(f1_score(trues_np, preds, average="macro", zero_division=0)),
            "acc_pct": float(accuracy_score(trues_np, preds) * 100.0),
            "mc2_coverage_pct": float(mc2_eval["marginal_coverage"] * 100.0),
            "abstention_pct": float(mc2_eval["abstention_rate"] * 100.0),
        }

    table_4_2 = {
        "temperature": temp_val,
        "uncalibrated": cls_summary(test_uncal_probs, test_trues),
        "calibrated": cls_summary(test_cal_probs, test_trues),
    }

    seg_df = pd.DataFrame(t43_records)
    table_4_3 = []
    for ds in ["pulmonology_cxr", "pulmonology_cxr_ext", "tcga_lgg", "busi", "ultrasound_nerve"]:
        sub = seg_df[seg_df["dataset"] == ds]
        d_m, d_lo, d_hi = bootstrap_ci(sub["dice"].values)
        i_m, i_lo, i_hi = bootstrap_ci(sub["iou"].values)
        table_4_3.append({
            "cohort": ds,
            "modality": sub["modality"].iloc[0],
            "n": int(len(sub)),
            "dice": [d_m, d_lo, d_hi],
            "iou": [i_m, i_lo, i_hi],
            "hd95": float(sub["hd95"].mean()),
        })
    d_m, d_lo, d_hi = bootstrap_ci(seg_df["dice"].values)
    i_m, i_lo, i_hi = bootstrap_ci(seg_df["iou"].values)
    table_4_3.append({
        "cohort": "Overall",
        "modality": "All Seg",
        "n": int(len(seg_df)),
        "dice": [d_m, d_lo, d_hi],
        "iou": [i_m, i_lo, i_hi],
        "hd95": float(seg_df["hd95"].mean()),
    })

    mc2_df = pd.DataFrame(t44_df_rows)
    table_4_4 = []
    for ds in ["pulmonology_cxr", "pulmonology_cxr_ext", "busi", "cmmd_mg", "kidney_ct_abn", "tcga_lgg", "ultrasound_nerve", "cbis_ddsm"]:
        sub = mc2_df[mc2_df["dataset"] == ds]
        table_4_4.append({
            "cohort": ds,
            "modality": sub["modality"].iloc[0],
            "n": int(len(sub)),
            "coverage_pct": float(sub["covered"].mean() * 100.0),
            "abstention_pct": float(sub["abstained"].mean() * 100.0),
            "mean_set_size": float(sub["set_size"].mean()),
        })
    table_4_4.append({
        "cohort": "Overall",
        "modality": "All 8 Cohorts",
        "n": int(len(mc2_df)),
        "coverage_pct": float(mc2_df["covered"].mean() * 100.0),
        "abstention_pct": float(mc2_df["abstained"].mean() * 100.0),
        "mean_set_size": float(mc2_df["set_size"].mean()),
    })

    out = {
        "table_4_2": table_4_2,
        "table_4_3": table_4_3,
        "table_4_4": table_4_4,
        "table_4_5": mnar_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("Saved verified Chapter 4 tables metrics to", OUT_JSON)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
