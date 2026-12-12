# Chapter 6


Conclusion

This chapter summarises novel engineering and methodology, presents the current data, modelling and validation landscape and highlights future work and potential clinical pathways.

6.1 Summary

This thesis explored if a prompt-driven model could simultaneously perform image-based anatomy identification and diagnosis across multiple imaging types, without compromising data isolation and uncertainty quantification. PanOrgan unifies 5 imaging types (CT, CXR, MG, MRI and US) and 8 expertly selected clinical data-sets (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve and cbis_ddsm) within a common PyTorch model.

Notable novel elements are:

1. Zero-Leakage Multi-Cohort Data Creation: After triaging 20,175 original data items, 5,120 distinct, de-duped scans from 4,400 distinct patients were obtained and divided (leakage_count = 0) using patient_id into precisely 70%/15%/15% training/validation/held-out sets. Within each, there is a 1:1:1:1 proportion of diagnostic classes (3,584 train, 768 pristine validation and 768 pristine held-out scans).
2. Unified Prompt-Driven MoE Model: OmniModalityStem accepts both 2D and 2.5D (slab_depth=5) images. OntologyPromptEncoder is used to encode expert-defined clinical prompts. A pre-trained ConvNeXt-Small visual encoder (49.45M parameters) is combined with LoRA (13.42M learnable parameters), along with 4 expert top-2 MoE and dual output heads to achieve a test accuracy of 80.47%, Macro-AUROC of 0.9505 and Dice score of 0.8068.
3. Optimisation with Data Augmentation: During training, the ConvNeXt-Small encoder is fixed. Mixed precision (FP16), alongside weight decay (0.15), dropout (0.45), label-smoothing (0.15) and targeted non-masked MixUp (α = 0.3, p = 0.35) are employed to avoid overfitting and ensure sharp segmented outputs.
4. Calibration, Non-engagement and Stress Validation: Post-hoc Temperature Scaling (ECE = 0.0409), Modality-Conditional Conformal Prediction (MC2, α = 0.10, 90.62% coverage), bootstrapped 1,000-resample confidence intervals and MNAR slice stress-testing (0% -> 20% -> 40% missing slices), enable thorough safety validation (Chapter 4).

6.2 Limitation

Despite its integrated design and zero-leakage data division, PanOrgan still has notable limitations that should be considered when seeking to apply it clinically:

Restricted Unique Patient Numbers per Clinical Focus Area: Whilst cbis_ddsm (46 scans) and ultrasound_nerve (438 scans) effectively add different anatomy, they are sourced from just 45 and 47 distinct individuals. Consequently, despite data being separated using patient_id, restricted patient numbers hamper multi-hospital deployment and elevate MC2 non-engagement for new patients.

Ultrasound Image Speckle and Varying Probe Angles: Neck B-mode ultrasound images are affected by high-speckle and variable probe angle. This naturally complicates brachial plexus nerve identification (Dice = 0.3229) compared to high-contrast chest X-ray (Dice = 0.9528) and brain FLAIR MRI.

Omission of Unlabelled and Poor Quality Datasets: Data-sets where positive and/or histopathology gold-standard labelling was not available (for example, nih_cxr14 and prostatex_mri) were not included in data triage to avoid labelling artefact. Thus supervised modelling of prostate and 14-class thorax data could not occur until such labelling is confirmed.

2.5D Slab-level Information versus 3D Volumetric Information: MRI and CT volumes are subdivided into 5-slice slabs to optimise GPU (8-16GB video memory) usage. However, this can compromise detection of extensive antero-posterior tumour spread within thick volumes by not encompassing complete 3D information.

Lack of Prospective Multi-centre Clinical Assessment: All data-sets are retrospectively sourced. Further work is crucially required to prospectively assess PanOrgan in multiple hospitals with consultant radiologists and live DICOM PACS, to further enable clinical deployment.

6.3 Future Work

Based on above results and recognised limitations, the following specific future work is proposed:

1. Increase Patient Numbers for CT and Ultrasound: Add further multi-centre CT and peripheral nerve US data-sets with > 200 unique individuals per data-set, to decrease sub-group heterogeneity and further narrow MC2 prediction collections.
2. Supervised Prostate Cancer Analysis: Obtain official accreditation for PROSTATEX histopathology labelling (or comparable multi-parametric prostate MRI data) to progress PanOrgan beyond its current stage 1 self-supervised foundation, to simultaneously analyse and grade prostate cancerous lesions.
3. Complete 3D Volumetric Information and Streamlined Models: Investigate lightweight 3D state- or hierarchical space attention decoders, to enable complete processing of 3D CT and MRI volumes, whilst retaining information in the third dimension.
4. Prospective Clinical Human-in-the-loop Assessment: Perform blinded human-in-the-loop hospital assessments to quantify whether the MC2 conformal non-engagement mechanism effectively shortens and improves radiologists' diagnostic accuracy.
5. Hospital Connectivity and Ongoing Validation: Encapsulate the validated inferencing process within a conventional DICOMweb/HL7 FHIR research interface and implement automatic monitoring for data-drift, together with regular re-validation using conformal prediction.
