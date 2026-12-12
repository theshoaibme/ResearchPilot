# Chapter 6


Conclusion

This final chapter recaps PanOrgan's engineering and empirical contributions, notes current dataset and validation limits, and outlines next steps toward clinical translation.

6.1 Summary

PanOrgan tests whether one prompt-conditioned PyTorch model can handle segmentation and diagnosis across five modalities (CT, CXR, MG, MRI, US) and eight cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, cbis_ddsm) without patient leakage or overconfidence.

Key contributions established in this work include:

1. Zero-Leakage Multi-Cohort Data Engineering: Auditing cut 20,175 raw scans down to 5,120 clean scans across 4,400 unique patients. All splits group strictly by patient_id (leakage_count = 0) at 70% / 15% / 15% with 1:1:1:1 class balance (3,584 train, 768 val, 768 test).

2. Unified Prompt-Conditioned MoE Architecture: Paired OmniModalityStem (1-slice 2D and 5-slice 2.5D inputs), OntologyPromptEncoder, a frozen ConvNeXt-Small backbone (49.45M parameters), and 13.42M trainable LoRA, 4-expert top-2 MoE, and dual-head parameters to reach 80.47% test accuracy, 0.9505 Macro-AUROC, and 0.8068 overall Dice.

3. Regularized Joint Optimization & Selective MixUp: Kept the visual encoder frozen under FP16 AMP with weight decay (0.15), dropout (0.45), label smoothing (0.15), and selective non-masked MixUp (α = 0.3, p = 0.35), curbing overfitting while keeping mask boundaries crisp.

4. Statistical Calibration, Abstention, and Stress Testing: Combined Temperature Scaling (ECE = 0.0409), MC2 conformal abstention (α = 0.10, 90.62% coverage), 1,000-resample bootstrap CIs, and MNAR missing-slice stress tests (0% -> 20% -> 40%) in Chapter 4.

6.2 Limitation

Despite its unified design and strict leakage controls, PanOrgan has several important limitations that must be weighed carefully before any clinical extrapolation:

Small Unique-Patient Counts in Specialized Cohorts: While cbis_ddsm (46 scans) and ultrasound_nerve (438 scans) add anatomical breadth, they come from just 45 and 47 unique patients. Limited patient diversity restricts cross-hospital generalization and pushes up MC2 abstention rates.

Acoustic Speckle and Boundary Ambiguity in Ultrasound: High-frequency speckle noise and probe tilt in B-mode neck ultrasound make brachial plexus boundaries far harder to segment (0.3229 Dice) than chest X-rays (0.9528 Dice) or brain FLAIR MRI.

Exclusion of Unlabeled and Noisy Archives: Dropping archives without verified labels (such as nih_cxr14 and prostatex_mri) kept supervision clean, but leaves supervised prostate and 14-label thoracic coverage out of scope until verified ground truth is available.

2.5D Slab Context vs. Full 3D Volumes: Five-slice CT and MRI slabs fit inside 8–16 GB VRAM. Thick volumetric scans can still lose long-range craniocaudal context.

Absence of Prospective Hospital Validation: All eight cohorts come from retrospective public archives. Before clinical use, prospective multi-center trials with radiologists on live DICOM PACS are still required.

6.3 Future Work

Building directly on these findings and limitations, five concrete directions are planned for future work:

1. Expanding Patient Diversity in CT and Ultrasound: Bring in multi-center renal CT and nerve ultrasound cohorts (> 200 unique patients each) to cut variance and shrink MC2 prediction sets.

2. Supervised Prostate Oncology Integration: Obtain verified PROSTATEX pathology labels (or comparable multiparametric prostate MRI sets) to extend Stage 1 self-supervised priors into joint prostate lesion segmentation and Gleason grading.

3. Full 3D Volumetric Context and Efficient Backbones: Test memory-efficient 3D state-space or hierarchical attention decoders so full volumetric CT/MRI series can be processed without dropping through-plane context.

4. Prospective Clinical Reader Studies: Run blinded clinician-in-the-loop trials in local hospitals to measure whether MC2 abstention flags measurably speed up reporting and cut diagnostic errors.

5. Hospital Interoperability and Continuous Auditing: Wrap the calibrated pipeline behind a standard DICOMweb / HL7 FHIR research API with automated drift checks and periodic conformal recalibration.
