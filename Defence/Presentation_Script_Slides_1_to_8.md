# PanOrgan Defense Presentation Script (Slides 1–8 — Easy English)

*(Matched 1-to-1 with your live Google Slides 1–8. Short, simple sentences—easy to read and speak naturally without memorizing.)*

---

### **Slide 1 — Title Slide**
> "Assalamu Alaikum. I am **MD. Shoaib Khan**, and my teammate is **Asmita Rahman**. Our project is supervised by **Dr. Md. Ali Hossain** and co-supervised by **Mayen Uddin Mojumder**. Today we are presenting our thesis project: **'The Pan-Organ Diagnostic Paradigm: A High-Capacity Foundation Model for Multi-Modality Medical Screening.'**"

---

### **Slide 2 — Outline**
> "Here is our presentation outline. First, we will cover the Introduction, Objectives, Background Study, and Gap Analysis. Then we will explain our Methodology and Results & Analysis. Finally, we will show what is new in our work, our Sample Dataset & Expected Output, Conclusion, and References."

---

### **Slide 3 — Introduction**
> "In hospitals, doctors check five types of scans every day: CT, Chest X-Ray, Mammography, MRI, and Ultrasound. Normally, each organ needs a separate AI model. That causes extra work, patient data leakage when slices are split randomly, and overconfident wrong answers. Our model, **PanOrgan**, solves this with one unified system. It does both segmentation and 4-class diagnosis across 5 modalities, using **5,120 clean scans** from **4,400 patients** with zero leakage, and flags uncertain cases for doctors to review."

---

### **Slide 4 — Objectives**
> "We have five main goals in this project:
> 1. **Clean Dataset:** Filter 20,175 raw scans down to 5,120 clean scans with zero patient overlap across train, validation, and test sets.
> 2. **Balanced Shards:** Pack them into 19 WebDataset shards (3.32 GB) with equal 1:1:1:1 class balance.
> 3. **Unified Architecture:** Combine 2D and 2.5D scans with clinical text prompts using OmniModalityStem, frozen ConvNeXt-Small (49.45M), and 13.42M trainable LoRA and Sparse MoE parameters.
> 4. **Safe Training & Calibration:** Train for 15 epochs with DiceFocalBoundaryLoss and MixUp, then add Temperature Scaling and MC2 conformal prediction.
> 5. **Stress Testing:** Test model stability when 20% or 40% of image slices are missing, using 1,000 bootstrap confidence intervals."

---

### **Slide 5 — Background Study**
> "This table compares four main groups of prior work:
> - **U-Net (2015):** Good for segmentation, but it does not classify diseases or take prompts.
> - **nnU-Net (2021):** Great self-configuring segmentation, but it trains a separate model for every dataset and has no uncertainty check.
> - **MedSAM & BiomedCLIP:** Multi-modal models, but they need manual box prompts or lack Sparse MoE routing.
> - **Temperature Scaling & Conformal Prediction:** Useful for safety, but they usually use one global threshold and are rarely tested with missing slices. PanOrgan brings all of these together."

---

### **Slide 6 — Gap Analysis**
> "From the literature, we found five clear gaps that PanOrgan solves:
> 1. **Separate Models:** Prior models work on one organ only; PanOrgan handles 5 modalities in one model.
> 2. **Data Leakage:** Random slice splits inflate accuracy; we split strictly by Patient ID with zero leakage.
> 3. **Class Imbalance:** Skewed datasets bias training; we balanced 5,120 clean scans equally (1:1:1:1).
> 4. **Overconfidence:** Standard models give high confidence on unclear Ultrasound or CT scans; our `[ABSTAIN]` gate flags them.
> 5. **Missing Data:** Most papers never test missing slices; we tested 20% and 40% slice truncation."

---

### **Slide 7 — Methodology**
> "Here is our step-by-step workflow:
> - **Left side (Data Pipeline):** We start with 20,175 raw scans, clean them to 5,120 scans across 8 cohorts, resize to 256×256, and split strictly by Patient ID with 1:1:1:1 class balance.
> - **Middle (Training Pipeline):** Scans and text prompts pass through `OmniModalityStem` and `OntologyPromptEncoder`, then through frozen `ConvNeXt + LoRA` and `4-Expert Sparse MoE`. The top branch trains segmentation (`DiceFocalBoundary`), and the bottom branch trains classification with `MixUp`, `Temperature Scaling`, and `MC2 Gate`. We save the best model at Epoch 14.
> - **Right side (Evaluation):** We test on 768 held-out scans, check Dice, AUROC, and ECE, run 20% and 40% missing-slice tests, and compare against baselines."

---

### **Slide 8 — Proposed Model Architecture**
> "Slide 8 zooms into our Dual-Branch architecture:
> - On the **left**, a 2D or 2.5D scan goes into `OmniModalityStem`, while the clinical text prompt goes into `OntologyPromptEncoder`.
> - Both pass through our frozen **ConvNeXt-Small + LoRA** encoder (`49.45M` frozen) and our **4-Expert Sparse MoE** (`13.42M` total trainable parameters).
> - Then it splits into **two branches**: the top **Segmentation Branch** uses a UNet-style decoder to output the anatomical mask (`0.8068` Dice, `0.7568` IoU). The bottom **Classification Branch** predicts the 4 classes, applies Temperature Scaling (`ECE = 0.0409`), and uses the **MC2 Conformal Gate** (`90.62%` coverage).
> - Together on the **right**, PanOrgan outputs the final calibrated diagnosis (`80.47%` accuracy, `0.9505` AUROC) or flags `[ABSTAIN]` if the scan is uncertain."
