# Chapter 2


Background

This chapter introduces the relevant clinical, theory and methodology for analysing multi-modal and multi-organ medical imagery; creating cohort-benefiting data; balancing class distributions; and calibrating probabilities. Relevant academic work from fields including neuro-oncology MRI, chest X-ray, breast mammography and ultrasound, kidney cancer CT, peripheral nerve ultrasound, bi-modal foundation models and conformal prediction is analysed. Summary tables of existing work are provided. Eight particular research challenges which PanOrgan addresses are further defined within this chapter.

2.1 Introduction

Multiple key physical concepts underpin contemporary medical radiology practice. Neurosurgeons diagnose low-grade brain gliomas utilising Fluid Attenuated Inversion Recovery (FLAIR) based Magnetic Resonance Imaging (MRI) so as to optimise soft tissue contrast between neoplastic spread and the host white matter [1], [2], [3]. Similarly, breast screening practitioners utilise a dual-imaging approach, comprising Digital Mammography (MG) and high frequency B-mode ultrasound (US) to analyse microcalcification and soft tissue, respectively. Chest Radiography (CXR) is widely implemented for initial, fast and low-radiation dose 2D imaging of the thoracic cage in order to detect pneumonia and opacification. [5], [6]. Within abdominal medicine, physicians assess kidney lesions via transverse Computed Tomography (CT) images that are quantified using Hounsfield units [8], [9]. Furthermore, anaesthetists identify the brachial plexus through ultrasound (US) to administer local anaesthetics, circumventing the need for ionising radiation [10], [26]. Due to the diverse range of imaging modalities, radiologists must undertake specialist, long-term education to analyse such images. Hospital reporting and imaging machine inter-patient variation frequently further impede practice efficiency [30].

Within the last decade, deep learning has evolved medical image analysis away from manually defined and fragile image analysis rules and toward holistic feature-based self-learning [11], [30]. Convolutional neural networks (CNNs), encoder-decoder networks and Vision Transformers (ViTs) automatically extract complex spatial and semantic image features. Moreover, by utilising pre-trained base networks and conducting efficient adaptation via methods such as Low-Rank Adaptation (LoRA) and Mixture-of-Experts (MoE) switching, it is possible to balance broad visual knowledge with model performance on limited specialist labelled data (see Chapter 3, Section 3.2.4).

Whilst there have been major innovations, current medical AI solutions predominantly address one organ type and one imaging modality. For instance, a chest X-ray categorisation model fails to analyse a transverse kidney CT image and a brain tumour detection model does not assist with ultrasound of the neck. Consequently, hospitals incur additional development burden by maintaining distinct software, pre-processing and model parameter sets for different radiology specialisms. This also denies under-represented data cohorts access to common learnt morphological information. Further, numerous studies generate over-optimistic results due to: random, as opposed to patient_id-based, data partitioning; failure to recognise and manage significant class and data set imbalances; non-addressal of over-confident probability outputs for equivocal instances; and lack of investigation into model functionality in situations where input data is absent [23], [36], [39].

In order to provide a sound basis for PanOrgan, this chapter is subdivided. Firstly, academic work relating to the five areas of imaging included within this study (CT, CXR, MG, MRI and US), bi-modal foundation models and probability calibration is analysed within Section 2.2. Secondly, a summary table of work (Table 2.1) and assessment of extant approaches are presented (Section 2.2.1). Section 2.3 then defines in detail the eight research issues tackled by PanOrgan. Previous systems are contrasted with PanOrgan in Table 2.2. Finally, this section illustrates how our model architecture addresses each of these research challenges. Section 2.4 provides a chapter overview and relates this foundational information to the data creation and system design procedures described in Chapter 3.

2.2 Literature Review

Automated medical imaging analysis has seen an evolution from traditional hand-designed radiomic features, specialist convolutional neural network (CNN) classifiers, and U-Net segmentation modules. More recently, automatic segmentation frameworks and large-scale multimodal foundation models have been explored. Here, I categorically review relevant literature relating to 1) radiological representation learning for each of our 5 modalities; 2) common multimodal modelling approaches; and 3) methods for quantifying model probability calibration.

Neuro-Oncology and Prostate MRI Representation Learning

MRI provides excellent soft tissue contrast and so is integral to neuro-oncology and gynaecological imaging [2, 3]. Ronneberger et al. [11] pioneered a U-Net - an encoder-decoder with mirrored structure and skip connections - that could effectively delineate structures from limited training data. Skip connections allow high-level feature maps to be passed from encoder to decoder up-sampling layers, allowing precise segmentation.

Building upon encoder-decoder approaches, Buda et al. [2] developed a deep learning system to both segment and correlate TCGA-LGG brain tumours from intra-operative FLAIR MRIs from multi-centre patient data. It was shown that deep convolutional models are effective at segmenting hyperintense brain tumours. However, neuro-oncology suffers from a common segmentation issue whereby tumour infiltration is indistinct from oedema. Furthermore, multi-centre MRI data commonly exhibits inter-site variability in image intensity and slice thickness [2, 53]. Attention and multi-scale U-Nets were further developed to refine segmentations by inhibiting distractor image activation and optimising both region-level Dice and pixel-wise Focal losses [20, 27, 32].

In addition, there exist partially or unlabelled datasets such as PROSTATEX [3, 4, 54]. These emphasise the importance of good data curation. If public test data lacks gold standard diagnostic information or has no positive supervisory labels then naïvely integrating such data into supervised multi-class training can introduce noisy or shifting pseudo-supervision. Hence, stringent data curation is required to distinguish between reliable, gold standard and noisy or unlabelled data sources.

Thoracic Radiography and Multi-Label Pulmonary Screening

Whilst chest x-ray is one of the most prevalent and extensively analysed medical imaging modalities, complexity arises due to superposition of thoracic structures and multi-label pathology. Wang et al. [5] published a large-scale hospital-wide ChestX-ray14 dataset (108,948 postero-anterior chest x-rays from 32,717 individuals) and illustrated that weakly supervised CNNs can both label and rough-locate chest pathology, by analysing natural language text reports. As people can concurrently suffer from multiple pathologies (for example, cardio- and pulmonary oedema and infiltration), multi-label binary cross-entropy loss functions have largely replaced mutually exclusive softmax in large scale chest X-ray multi-task learning.

Building upon this, Rajpurkar et al. [12] utilised a 121 layer DenseNet (CheXNet) to train on ChestX-ray14 and proved that deep convolutional models can achieve comparable or better F1 scores to the mean of human radiologists in pneumonia identification, provided appropriate patient stratified validation is conducted. However, subsequent research identified significant generalisation issues for chest X-ray models. Frequently, models trained on non-segmented x-rays become fixated on non-relevant discriminators such as x-ray text annotations, site logos and clavicle orientation, rather than on true thoracic tissue [35]. Concurrent diagnostic and segmentation tasks ensure that learnt features relate specifically to the lungs [6, 7]. Nevertheless, highly skewed class distributions between typical and healthy lung appearances and less common thoracic pathologies exist. Moreover, when deploying a model in a new hospital, inter-site data distribution variance compromises probability calibration [23, 35].

Renal Oncology CT Tumor Grading

Axial CT is predominantly used to stage renal lesions and analyse clear cell renal cell carcinomas (TCGA-KIRC). Being able to non-invasively determine a patient's renal tumour grade (G1/G2 is low grade, G3/G4 is high grade) from pre-op CT scans enables urologists to judge a tumour's biologic behaviour and determine whether surgery or active monitoring should occur [8, 9]. Previously, radiomic texture features were extracted from manually defined regions-of-interest (ROIs) and analysed using traditional decision tree and support vector machine classifiers [9].

Recently, 2D and 3D convolutional networks along with multimodal integration of clinical information have been deployed to learn renal tumour grading directly from axial CT data [25]. Although such models perform well on in-house data, renal CT grading is susceptible to specific issues. Publically available labelled renal CT data frequently corresponds to a limited number of individuals and yet each person will provide many consecutive axial CT slices. Consequently, when data is stratified randomly at the slice level (rather than by patient_id), there is often substantial overlap of neighbouring slices between the training and test data [36]. This causes inflated test performance through rote learning of thoracic anatomy and obscures the lack of sensitivity to uncommon renal grades in new patient data.

Peripheral Nerve Ultrasound Segmentation

Compared to MRI or CT, B-mode ultrasounds are characterised by very different levels of inherent image noise. Real time ultrasound of the neck is utilised in regional anaesthesia and analgesia to accurately position needles proximal to the brachial plexus [10]. Automatic nerve segmentation can therefore be employed to emphasise nerves - which are hypo-echoic - relative to the surrounding musculature and fascia.

Although various approaches including U-Net, residual encoders/decoders and CNN-Transformer composites have been investigated for brachial plexus segmentation [26, 28], ultrasound segmentation performance generally lags behind that achieved for chest X-ray and brain MRI [26]. Firstly, ultrasound images are pervasively corrupted by high frequency 'speckle' noise which disrupts localised edge definition. Secondly, the angle of the ultrasound transducer can cause variation in apparent nerve morphology frame-by-frame. Finally, nerves are often minute and thus there exists a highly imbalanced foreground (the nerve) vs. background ratio. Standard cross-entropy loss favours the majority background class and so, in ultrasound segmentation, multi-component losses (Dice, Focal and edge) and common encoder image modality prior knowledge are especially beneficial [20, 32, 33].

Multimodal Biomedical Foundation Models

To address the siloed nature of individual modality and organ models, recent work has sought to develop general and promptable multimodal models. nnU-Net [13] was proposed and validated on numerous global segmentation data sets. It was shown to be more effective than arbitrary model alterations to firstly fingerprint, secondly normalise, and thirdly automatically configure model structure. Although it provided an excellent engineering template for medical imaging segmentation, nnU-Net still generates distinct models for each data source and does not facilitate multi-task diagnostic labelling or promptable text inputs.

Alongside advances in Vision-Language models, efforts have been made to integrate dissimilar modalities within one model and prompt such a model. Zhang et al. [17] constructed BiomedCLIP by contrastively encoding 15 million biomedical figure-title pairs (PMC-15M) with a PubMedBERT text encoder and Vision Transformer visual encoder. This model successfully realised zero-shot multi-modal semantic search and classification across varied medical fields. Similarly, Ma et al. [18] trained a multi-task promptable segmentation model (MedSAM) on 1.57 million medical image-mask data-points from 10 modalities. It was shown that a promptable segmentation foundation model can be prompted by bounding boxes to effectively segment a wide range of organs. Further, multimodal models such as MedCLIP-SAM [19] have integrated promptable text and segmentation. Nonetheless, most models still necessitate manual bounding box or point prompts for spatial input and/or necessitate a two-stage workflow comprising zero-shot multi-modal semantic search and dense segmentation. Rarely are such models equipped with sparse Mixture-of-Experts (MoE) sub-model selection to optimally balance global multi-modal and modality specific modelling capability [16].

Probability Calibration, Conformal Prediction, and Missing-Data Robustness

Whilst models may achieve high levels of accuracy or Dice similarity, they can still be unsafe if their confidence is excessive for ill-defined or novel data. Guo et al. [23] comprehensively revealed that current state-of-the-art deep neural networks (with batch normalisation) are badly calibrated and tend to always produce over-confident softmax probability estimates. They proved that post hoc Temperature Scaling - where a unique temperature value, T, is optimised on a validation set and subsequently applied to a model's logit outputs before softmax - can decrease Expected Calibration Error (ECE).

Nevertheless, even following temperature scaling, univocal predictions can still be unsuitable for equivocal clinical data. Conformal Prediction (CP) [24] formulates a method to transform a model's calibrated scores into prediction intervals C(x) that provide finite-sample marginal coverage:

P(Ytest ∈ C(Xtest)) ≥ 1 − α

For a selected degree of miscoverage (e.g., 0.10 which equates to a required 90% coverage), conformal prediction can be utilised. Medical imaging research has recently widened its scope to additionally account for covariate shift, labelling error and segmentation masks together with sub-group fairness [37], [38], [50]. A universal conformal prediction value can however lead to inadequate coverage for less common and/or high-noise modalities (e.g., ultrasound and/or paediatric CT) and over-coverage for easily segmented modalities. Modality-Conditional Conformal Prediction (MC2) remedies this issue by enabling per-modality/cohort quantile calibration. This ensures that inconclusive modality segments invoke multiple class 'abstain' prediction sets (|C(x)| > 1) for expert assessment, rather than allowing uncorrected false predictions.

Medical images often also suffer from either unavailability of image slices or non-random (MNAR) multi-modal data incompleteness caused by a range of scanning and/or motion related issues [39], [40]. Moreover, limited multi-modal evaluations investigate the effect on segmentation Dice and classification F1 of systematically inducing slice (or channel) missingness (0% -> 20% -> 40%). As such, there is insufficient understanding around the robustness of medical imaging tools to partial data loss.

Summary of Literature Reviewed

Our review identified key methods from the medical imaging literature investigating the above six topics and analysed their approaches, outcomes and constraints for multi-organ analysis.

Table 2.1: Summary of Literature Reviewed


| Study | Year | Domain / Modality | Approach | Key Finding | Limitation / Relevance |
| --- | --- | --- | --- | --- | --- |
| Ronneberger et al. [11] | 2015 | Biomedical Segmentation | Symmetric U-Net with skip connections (MICCAI) | Accurate boundary localization on small annotated medical datasets | Single-task segmentation only; no classification or prompt conditioning |
| Wang et al. [5] | 2017 | Thoracic CXR | Weakly supervised CNN (ChestX-ray8/14) | Established hospital-scale multi-label CXR screening (32,717 patients) | Single modality (CXR); no cross-organ segmentation or calibration |
| Rajpurkar et al. [12] | 2017 | Thoracic CXR | 121-layer DenseNet (CheXNet) | Matched radiologist F1 on pneumonia screening with patient-level splits | Vulnerable to spurious CXR border cues without lung segmentation |
| Guo et al. [23] | 2017 | Confidence Calibration | Post-hoc Temperature Scaling (ICML) | Exposed deep network overconfidence; restored probability calibration via scalar T | Calibration only; provides no formal conformal abstention sets |
| Litjens / Armato et al. [3], [4] | 2014–2018 | Prostate MRI | Multiparametric PROSTATEX benchmark | Standardized pelvic MRI lesion assessment across T2W and DWI sequences | Public test labels withheld; unused by standard supervised-only pipelines |
| Buda et al. [2] | 2019 | Brain MRI (TCGA-LGG) | FLAIR U-Net segmentation & radiogenomics | Reliable automated glioma contouring across multi-institutional MRI | Single-organ pipeline; sensitive to scanner intensity shift |
| Kocak / Tabibu et al. [9], [25] | 2019 | Renal CT (TCGA-KIRC) | Radiomics & CNNs for G1/G2 vs. G3/G4 grade | Non-invasive preoperative renal tumor grade differentiation from CT | Small unique-patient counts; high slice-leakage risk if split naively |
| Isensee et al. [13] | 2021 | Biomedical Segmentation | Self-configuring nnU-Net (Nature Methods) | Systematic pipeline fingerprinting outperformed custom single-task CNNs | Trains isolated per-dataset models; no joint classification or text prompts |
| Angelopoulos & Bates [24] | 2021–2023 | Uncertainty Quantification | Distribution-free Conformal Prediction | Finite-sample coverage guarantees via calibrated prediction sets | Global thresholds can under-cover noisy or rare clinical modalities |
| Zhang et al. (BiomedCLIP) [17] | 2023–2024 | Multimodal Vision-Language | Contrastive PubMedBERT + ViT (15M pairs) | Strong cross-modal biomedical retrieval and zero-shot classification | Lacks dense pixel segmentation head and conformal abstention |
| Ma et al. (MedSAM) [18] | 2024 | Universal Medical Seg | Promptable ViT segmenter (1.57M pairs, Nat. Commun.) | Generalized segmentation across 10 medical imaging modalities | Requires manual box prompts; no joint classification or MC2 calibration |
| Brachial Plexus US Studies [10], [26] | 2023–2025 | Neck Ultrasound | U-Net & hybrid boundary-loss segmenters | Automated peripheral nerve localization for regional anesthesia | Heavy acoustic speckle lowers Dice; benefits from cross-organ priors |


2.2.1 Existing Solutions

Whilst diverse, medical imaging methods generally belong to one of four classes, each tackling some facets of medical imaging analysis but with significant omissions.

Unimodal specialism includes medical imaging analysers for chest X-ray [5], [12], brain FLAIR imaging [2], kidney CT scoring [9], [25] and brachial plexus ultrasound [10], [26]. Although these achieve strong unimodal analytical performance, a hospital would need to develop distinct pre-processing, training and checkpointing procedures for different organs and scanners. As no inter-model information is shared, limited data modalities including kidney CT and neck ultrasound are unable to exploit knowledge encoded from more prevalent modalities such as MRI and CXR.

Autonomous medical imaging analysers (typically led by nnU-Net [13]) automatically standardise, re-sample and define U-Net structures for a variety of 2D and 3D data. Although nnU-Net removes the need for manual fine-tuning of segmentation hyper-parameters, it continues to generate stand-alone models, does not include multi-modal diagnostic analysis heads and lacks prompt integration with a medical ontology. Furthermore, it does not implement a mechanism for uncertain prediction.

Comprehensive vision-language models (including BiomedCLIP [17], MedSAM [18] & MedCLIP-SAM [19]) show that general encoders can analyse multiple organs and modalities. Nevertheless, these typically necessitate manual box or point prompts for each slice, and/or fail to simultaneously conduct zero-shot text analysis and pixel-wise segmentation. In addition, few concurrently apply strict 1:1:1:1 class balance per-patient during data-sharding and do not couple fixed encoders with calibrated conformal prediction.

Following training, post hoc calibration and conformal analysis [24], [37] can further enhance the reliability of unimodal analysers via logit adjustment and/or prediction set generation. However, these are infrequently embedded within a unified multi-task MoE architecture alongside modality-conditional conformal quantiles (MC2) and MNAR slice loss experiments. Thus, their response to multi-organ shift and partial data loss is largely unstudied.

2.3 Gap Analysis

Our review and investigation of current medical imaging approaches unveiled eight technical and clinical issues which have informed the design of our PanOrgan system:

1. Modality Disaggregation: Typically, different medical imaging analysers are trained for each organ and scanner type [30]. Consequently, hospitals must maintain distinct checkpointing systems. Limited data modalities such as kidney CT and neck ultrasound are thus unable to utilise structural knowledge derived from more widely available MRI and CXR data.
2. Image-Level Data Leakage: Whereas many medical imaging analyses divide 3D CT and/or MRI data using random image-wise data-sharding, they infrequently do so by patient_id [36]. Subsequent cross-validation and testing therefore erroneously mix slices from the same patient, leading to inflated analysis performance through structural rote learning. Crucially, such analyses fail for novel patients.
3. Class and Cohort Data Asymmetry: Aggregating open-access medical data leads to highly imbalanced numbers of, and labelling for, different classes and cohorts. Training on unadjusted data enables highly represented cohorts to disproportionately influence the training process. In addition, basic pre-data-shard over-sampling introduces cross-validation and testing sets to redundant data [36], [51].
4. Separated Segmentation and Diagnostic Analysis: Rarely are high-resolution structural segmenters and multi-class and/or -label diagnostic analysers co-optimised within a unified, sparsely-parameterized Mixture-of-Experts (MoE) medical imaging analyser incorporating structured medical prompts.
5. Sensitivity to Multi-centre Data Imperfections: Open-access, multi-cohort data is often characterised by absent slices, unconfirmed labelling and/or excessive replication. Unless precluded by systematic cross-cohort and foreground quality assurance, such imperfections covertly elevate model training performance.
6. Unadjusted Softmax Confidence: Conventional cross-entropy based analysers yield over-confident probability outputs [23], [47]. Post hoc Temperature Scaling is typically absent and there are no formal assurances around finite-sample prediction sets.
7. Missing Modality-Conditional Conformal Prediction: Universal conformal analysis fails to account for differing noise and cohort sizes between modalities. Given the increased noise and/or reduced cohort size associated with ultrasound and/or paediatric CT data, Modality-Conditional Conformal Prediction (MC2) is needed to invoke defined 'abstain' prediction sets for inconclusive data, rather than accepting erroneous predictions [37], [51].
8. Insufficient Investigation into Missing Data (MNAR): Rarely are multi-modal medical data analyses methodically evaluated for their sensitivity to data loss where up to 40% of expected slices/channels are Missing Not At Random (MNAR) [39], [40].

Table 2.2: Comparison of Existing Research with the Present Research.


| Criterion | Wang et al. [5] | Isensee et al. (nnU-Net) [13] | Ma et al. (MedSAM) [18] | Conformal Medical AI [24], [37] | Proposed PanOrgan |
| --- | --- | --- | --- | --- | --- |
| Multi-Modality (CT, CXR, MG, MRI, US) | No (CXR only) | Separate per task | Yes | Task-specific | Yes (5 Modalities) |
| Joint Segmentation + Classification | No (Cls + weak box) | No (Seg only) | No (Seg only) | No (Cls only) | Yes (Dual Heads) |
| Clinical Ontology Prompt Conditioning | No | No | Box/Point prompt | No | Yes (OntologyPromptEncoder) |
| Strict Zero Patient-Level Leakage | Patient-split | Dataset-dependent | Cohort-dependent | Split-dependent | Yes (leakage_count = 0) |
| Exact 1:1:1:1 Class Balance (Zero Duplicates) | No | Loss/sampling | No | No | Yes (3,584 / 768 / 768) |
| Frozen Backbone + LoRA/MoE Adaptation | No | No | No | No | Yes (49.45M + 13.42M) |
| Temperature Scaling + MC2 Abstention | No | No | No | Yes | Yes (α = 0.10) |
| MNAR Missingness Stress Testing | No | No | No | No | Yes (0% -> 20% -> 40%) |


How the Present Research Addresses the Gaps

Our PanOrgan system directly tackles the above eight issues and is realised as an integrated PyTorch implementation (described in detail in Chapter 3, Section 3.2). The OmniModalityStem fuses 2D and 2.5D/3D slice data from MRI, CT, CXR and US. OntologyPromptEncoder then embeds structured medical prompts within a common sparsely-parameterised Mixture-of-Experts (MoE) backbone. High-resolution structure segmenters and diagnostic analysers – with the latter further enhanced by classification-exclusive MixUp (α=0.2, p=0.25) – are co-trained so that structural data informs disease analysis.

To avoid data leakage, 5,120 non-redundant scans (from 4,400 individual patients) – selected from 20,175 original data points belonging to 8 cohorts and 5 modalities – are strictly data-sharded by patient_id (leakage_count = 0) following a 70%/15%/15% division. These subsets are equally distributed across classes (1:1:1:1) comprising 3,584 training, 768 non-training validation and 768 non-training test rows. Fixing the pre-trained ConvNeXt-Small encoder (49.45M parameters) and fine-tuning 13.42M LoRA, MoE and two-headed parameters avoids over-fitting. Finally, post hoc Temperature Scaling, Modality-Conditional Conformal Prediction (MC2 at α = 0.10) and MNAR slice truncation experiments (0% -> 20% -> 40%) allow rigorous pre-clinical assessment of analytical performance and diagnostic confidence.

2.4 Summary

This chapter introduced the clinical and technical context for multi-organ medical imaging analysis. It explored advances in brain MRI, thoracic CXR, breast MG/US, kidney CT, peripheral nerve US, multi-modal foundation analysers and conformal analysis.

Table 2.1 emphasised how data leakage, modality disaggregation and unadjusted analysis outputs hamper medical imaging reliability. Through 0-leakage 70/15/15 data-sharding, 1:1:1:1 distribution, fixed-encoder fine-tuning (LoRA + MoE) and MC2 prediction abstention (see Chapter 3), PanOrgan effectively resolves these issues.
