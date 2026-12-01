# Chapter 6

# Conclusion

This chapter summarizes the key engineering and methodological contributions of **PanOrgan**, honestly examines the current dataset, modeling, and validation limitations of the study, and outlines concrete directions for future research and clinical translation.

## 6.1 Summary

This thesis investigated whether a single prompt-conditioned neural framework can unify anatomical segmentation and diagnostic classification across heterogeneous radiological modalities without sacrificing split integrity or uncertainty awareness. Rather than maintaining isolated single-organ networks, **PanOrgan** integrates four imaging modalities (`MRI`, `CT`, `CXR`, and `US`) and six clinical cohorts (`tcga_lgg`, `prostatex_mri`, `pulmonology_cxr`, `nih_cxr14`, `tcga_kirc_ct`, and `ultrasound_nerve`) inside one shared PyTorch architecture.

Key contributions established in this work include:

1. **Zero-Leakage Multi-Cohort Data Engineering:** All `10,994` original scans across `3,079` unique patients were partitioned strictly by `patient_id` (`leakage_count = 0`) into `train`, `val`, and `test` splits before applying deterministic `1:1` class and cohort balancing exclusively to the training partition (`18,462` balanced training rows; `1,716` untouched validation rows; `1,694` untouched test rows).
2. **Unified Prompt-Conditioned `MoE` Architecture:** `OmniModalityStem` harmonizes 2D planar images (`slab_depth = 1`) and 2.5D volumetric slabs (`slab_depth = 5`), `OntologyPromptEncoder` injects structured clinical task prompts (`text_dim = 512`), and a `ConvNeXt` + `LoRA` (`rank = 8`) backbone with `4`-expert `top-2` sparse `MoE` routing feeds joint segmentation (`DiceFocalBoundaryLoss`) and classification heads.
3. **Self-Supervised Pretraining and `MixUp` Regularization:** Unlabeled `prostatex_mri` scans contribute transferable anatomical priors via Stage 1 masked reconstruction (`ma_ugm`, `mask_ratio = 0.65`), while classification-only `MixUp` ($\alpha = 0.2, p = 0.25$) regularizes downstream decision boundaries without blurring pixel segmentation masks.
4. **Statistical Calibration, Abstention, and Stress Testing:** Post-hoc Temperature Scaling, Modality-Conditional Conformal Prediction (`MC2`, $\alpha = 0.10$), `1,000`-resample bootstrap confidence intervals, and `MNAR` missing-slice stress tests (`0% -> 20% -> 40%`) provide a rigorous safety-oriented evaluation protocol (final held-out metric slots `[TBD]` in Chapter 4, Pages [TBD]–[TBD], reserved for completion of the cloud training run).

## 6.2 Limitation

Despite its unified design and strict leakage controls, PanOrgan has several important limitations that must be weighed carefully before any clinical extrapolation:

* **Small Unique-Patient Counts in Specialized Cohorts:** Although `tcga_kirc_ct` (`1,200` slices) and `ultrasound_nerve` (`1,500` frames) provide substantial slice counts, they originate from only `15` and `47` unique patients respectively. Even with strict `patient_id` splitting, limited patient diversity constrains cross-hospital generalization and can raise `MC2` abstention rates on unseen subjects.
* **Acoustic Speckle and Boundary Ambiguity in Ultrasound:** B-mode neck ultrasound suffers from high-frequency speckle noise and probe-angle variation, making brachial plexus nerve boundaries inherently harder to segment than high-contrast chest radiographs or brain FLAIR MRI.
* **Unlabeled Prostate MRI Supervision:** Because public `prostatex_mri` test partitions withhold clinical pathology labels under restricted challenge credentials, the cohort contributes only to Stage 1 self-supervised representation learning (`label = -1`) rather than supervised prostate lesion classification.
* **2.5D Slab Context vs. Full 3D Volumes:** Grouping volumetric `MRI` and `CT` scans into `5`-slice slabs balances memory efficiency on `8–16 GB` GPUs against full 3D spatial context, which may miss long-range craniocaudal tumor extent across thick volumes.
* **Absence of Prospective Hospital Validation:** All cohorts are curated from retrospective public archives. Prospective multi-center clinical evaluation with board-certified radiologists and live DICOM PACS workflows has not yet been conducted, and final cloud fine-tuning metrics remain pending (`[TBD]`).

## 6.3 Future Work

Building directly on these findings and limitations, five concrete directions are planned for future work:

1. **Expanding Patient Diversity in CT and Ultrasound:** Incorporating multi-institutional renal CT and peripheral nerve ultrasound cohorts with larger unique-patient counts (`> 200` patients per cohort) to reduce subgroup variance and tighten `MC2` prediction set sizes.
2. **Supervised Prostate Oncology Integration:** Securing institutional credentials for `PROSTATEX` pathology labels (or equivalent multiparametric prostate MRI benchmarks) to extend PanOrgan from Stage 1 self-supervised priors into full joint prostate lesion segmentation and Gleason grading.
3. **Full 3D Volumetric Context and Efficient Backbones:** Exploring memory-efficient 3D state-space or hierarchical attention decoders so full volumetric CT/MRI series can be processed without losing through-plane context.
4. **Prospective Clinical Reader Studies:** Conducting blinded clinician-in-the-loop evaluations in local hospital settings to measure whether `MC2` conformal abstention flags measurably reduce radiologist reporting time and diagnostic error rates.
5. **Hospital Interoperability and Continuous Auditing:** Packaging the calibrated inference pipeline behind a standard DICOMweb / HL7 FHIR research interface with automated drift monitoring and periodic conformal recalibration.
