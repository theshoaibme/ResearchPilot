# PanOrgan FYDP Defence & Report Ruleset

This document defines the mandatory, non-negotiable rules for **all AI agents** (Antigravity, Cursor, Codex, Claude, Gemini, etc.) assisting with the **Final Year Design Project (FYDP) Report, Defense Slides, and Viva Preparation** in this repository.

---

## 1. Strict Version Isolation (Internal Ground Truth)

- **Exclusive Ground Truth:** Every architectural description, dataset statistic, training hyperparameter, and evaluation metric in the FYDP Report and Defense **MUST** come strictly from the **`3.1`** implementation:
  - `V3/reports/PanOrgan_3.1_Report.md`
  - `V3/README.md`
  - `V3/configs/v3_panorgan.yaml`
  - `V3/scripts/train_v31_upgrade.py`
  - `V3/scripts/add_v31_labeled_cohorts.py`
- **Excluded Branches:** **NEVER** mix, cite, or import datasets, sample counts, head names, or metrics from `3.2`, `4.0`, `4.1`, or `4.2` (or Hugging Face `theshoaibme/PanOrgan` 17-cohort expansions) into any FYDP report chapter or defense material unless the user explicitly overrides this rule in writing.

---

## 2. Never Display PanOrgan Version Numbers in the FYDP Report

- **Zero Version Labels:** Inside the FYDP Report (`FYDP Report Template_v2.1.docx`) and defense slides/prose, **NEVER** write any PanOrgan version number or release tag (`3.1`, `V3.1`, `Version 3.1`, `V3`, `Release 3`, `PanOrgan 2`, `3.2`, `4.0`, `4.1`, `4.2`, etc.).
- **Canonical Naming:** Always refer to the framework cleanly as **PanOrgan** (or by the full thesis title: *The Pan-Organ Diagnostic Paradigm: A High-Capacity Foundation Model for Multi-Modality Medical Screening*).
- **Curriculum Phrasing Without Version Tags:** Describe the training progression using stage names only:
  1. *Self-Supervised Pretraining (SSL)*
  2. *Joint Multi-Task & Calibration Training*
  3. *Five-Modality MixUp Optimization*

---

## 3. Verified Ground-Truth Numbers (Zero Fabrication)

All numbers used in FYDP writing must match these verified `3.1` records:

### Dataset & Zero-Leakage Curation
- **Total Sharded Samples:** `11,735` (`8,078 train / 1,839 val / 1,818 test`)
- **Unique Patients:** `3,777` across `8` clinical cohorts and `5` imaging modalities (`MRI`, `CT`, `CXR`, `US`, `MG`)
- **Patient Leakage:** `0` (`leakage_count = 0`, strictly grouped by `patient_id`)
- **Active Supervised Pool:** `7,266 train / 1,642 val / 1,818 test` (`prostatex_mri` with `1,198` samples across `25` patients is used strictly for unlabeled SSL)
- **8 Cohorts:**
  1. `tcga_lgg` (`MRI`, `3,929` samples, `110` patients — brain tumor joint seg & cls)
  2. `pulmonology_cxr` (`CXR`, `2,000` samples, `2,000` patients — lung seg & 4-class pulmonary cls)
  3. `ultrasound_nerve` (`US`, `1,500` samples, `47` patients — brachial plexus nerve seg & presence)
  4. `tcga_kirc_ct` (`CT`, `1,200` samples, `15` patients — renal grade `G1/G2` vs `G3/G4`, NCI GDC)
  5. `prostatex_mri` (`MRI`, `1,198` samples, `25` patients — unlabeled SSL)
  6. `nih_cxr14` (`CXR`, `1,167` samples, `882` patients — 14-finding thoracic cls)
  7. `busi` (`US`, `653` samples, `653` patients — breast ultrasound joint seg & cls)
  8. `cbis_ddsm` (`MG`, `88` samples, `45` patients — breast mammography `BENIGN` vs `MALIGNANT`)

### Architecture & Training
- **Core Modules:** `OmniModalityStem` (2D/3D spatial harmonization), `OntologyPromptEncoder` (clinical prompt conditioning), Shared Backbone, Joint Segmentation & Classification Heads.
- **Regularization & Calibration:** `MixUp` (`alpha = 0.2`, `p = 0.25`), post-hoc Temperature Scaling (`T = 1.0354`), Marginal Conformal Calibration (`MC2`, `alpha = 0.10`, targeting `90%` coverage).
- **Training Summary:** `5` epochs of 5-modality MixUp fine-tuning (`train_loss = 2.4089`, `val_loss = 3.8846`, `val_dice = 0.8404`, `val_f1 = 0.8938`, `val_acc = 87.15%`, composite `0.8671`).

### Held-Out Test Metrics
- **Classification (`n = 1,629`, Temperature Scaled `T = 1.0354`):**
  - `ROC-AUC = 0.9593` (`0.9590` uncalibrated)
  - `Accuracy = 85.57%`
  - `Macro-F1 = 0.8814`
  - `Macro Precision = 0.8832`, `Macro Sensitivity (Recall) = 0.8802`, `Macro Specificity = 0.9358`
  - `ECE = 0.0784` (`0.0611` uncalibrated), `Brier Score = 0.2499` (`0.2483` uncalibrated)
- **Segmentation (`n = 1,246`, Mean & 95% Bootstrap CI):**
  - `Overall Dice = 0.8465` (`0.8294–0.8627`), `IoU = 0.8088` (`0.7914–0.8249`), `HD95 = 10.30 mm`
  - Per-cohort Dice: `pulmonology_cxr = 0.9664`, `tcga_lgg = 0.8901`, `busi = 0.7677`, `ultrasound_nerve = 0.6402`
- **Conformal Prediction (`MC2`, `alpha = 0.10`):**
  - Overall marginal coverage: `92.51%`, average set size: `1.7397`, abstention rate: `29.59%`
  - `busi`: `91.74%` coverage with abstention reduced from `30.28%` to `11.01%`

---

## 4. Document & Workflow Integrity Rules

1. **Google Docs / `.docx` Preservation:** When editing `FYDP Report Template_v2.1.docx` via Google Workspace (`gdrive`), never alter section breaks, front-matter Roman page numbers (`i–viii`), Chapter 1+ Arabic numbering (`1, 2, 3...`), styles, or unrelated chapters.
2. **Do Not Edit Without Explicit Approval:** Never modify any chapter of the FYDP report unless the user explicitly instructs you to update that specific chapter.
3. **Zero Unverified Claims:** Never invent citations, p-values, hardware specs, or benchmark comparisons not present in the repository's verified `V3` files.
