# Master's Thesis Research Proposal

## Uncertainty-Aware Brain Tumor Segmentation from Multimodal MRI

**Research Area:** Medical Image Analysis, Computer Vision, Deep Learning, Reliable AI  
**Proposed Framework:** PyTorch, MONAI, 3D U-Net, FastAPI, React  
**Primary Dataset:** BraTS 2023 GLI  
**Final Deliverable:** Research model, quantitative evaluation, and a live interactive web application

---

## 1. Abstract

Brain tumor segmentation from magnetic resonance imaging (MRI) is an important research problem in medical image analysis. Deep learning models can automate the identification of tumor-related regions, but their predictions may contain errors, particularly around ambiguous boundaries or complex tumor structures. A segmentation mask alone does not indicate how reliable a prediction is.

This project proposes a resource-efficient, uncertainty-aware brain tumor segmentation system using multimodal MRI. A compact three-dimensional U-Net (3D U-Net) will be developed and evaluated using the BraTS 2023 GLI dataset. The research will investigate whether uncertainty estimates can help identify potentially unreliable segmentation predictions.

The study will begin with a small pilot dataset and memory-efficient training on an existing Dell Precision 5550 laptop equipped with an NVIDIA Quadro T2000 Max-Q GPU with 4 GB VRAM. The project will expand its experimental scope only when supported by the available computational resources.

The final deliverable will include a live web application through which users can inspect MRI images, visualize predicted tumor regions, view uncertainty maps, and examine quantitative results. The application will serve as a research demonstration rather than a clinically validated diagnostic system.

## 2. Introduction

Magnetic resonance imaging provides detailed information about brain anatomy and abnormalities. In brain tumor research, segmentation involves identifying tumor-related regions within three-dimensional MRI volumes.

Manual segmentation requires time and specialist effort. Deep learning approaches, particularly convolutional neural networks and U-Net architectures, have demonstrated their usefulness for medical image segmentation.

However, a model can generate incorrect predictions while still producing a visually convincing segmentation map. This creates a need to investigate methods that provide information about prediction uncertainty.

This project will combine a compact segmentation model with an uncertainty-estimation approach and evaluate whether uncertainty can help identify segmentation errors. A web-based interface will make the resulting model and its outputs accessible for academic demonstration.

## 3. Problem Statement

A deep learning model may generate incorrect brain tumor segmentations because of unclear tumor boundaries, complex tumor appearance, or limitations in the training data.

Conventional segmentation evaluation measures how closely predictions match reference masks. However, these measurements do not necessarily explain whether uncertainty estimates can identify the regions in which a model is likely to make mistakes.

The research problem is therefore to determine whether an uncertainty-aware approach can provide useful information about the reliability of brain tumor segmentation predictions while remaining feasible on limited computing hardware.

## 4. Research Aim

To develop and evaluate a resource-efficient 3D U-Net for multimodal brain tumor MRI segmentation and investigate whether uncertainty estimation can help identify unreliable predictions.

## 5. Research Questions

### Primary research question

To what extent can uncertainty estimation help identify unreliable predictions made by a compact 3D U-Net for brain tumor segmentation from multimodal MRI?

### Supporting questions

1. How accurately can a compact 3D U-Net segment tumor regions in held-out MRI cases?
2. How strongly are the model's uncertainty estimates associated with actual segmentation errors?
3. Does uncertainty-based error identification provide useful information beyond a simple confidence-based baseline?
4. How can the model and its uncertainty estimates be integrated into an understandable, interactive web application?

The final research gap and experimental comparisons will be established through a focused literature review and discussion with the supervisor.

## 6. Research Objectives

The project will pursue the following objectives:

1. Review existing literature on brain tumor segmentation, compact 3D U-Net architectures, and uncertainty estimation.
2. Audit the BraTS 2023 GLI dataset and verify MRI modalities, segmentation masks, and label definitions.
3. Establish a reproducible patient-level training, validation, and test split.
4. Develop a compact 3D U-Net using memory-efficient MRI patch training.
5. Evaluate segmentation performance using Dice score and sensitivity, with additional metrics where appropriate.
6. Implement one computationally feasible uncertainty-estimation method.
7. Investigate whether uncertainty can distinguish more reliable predictions from predictions containing errors.
8. Develop a live web UI/UX application for MRI visualization, segmentation overlays, uncertainty maps, and quantitative results.
9. Document the methodology, experimental findings, limitations, and reproducibility requirements.

## 7. Dataset

### 7.1 Primary dataset

The proposed dataset is the BraTS 2023 GLI training dataset, which has already been downloaded locally.

The current local copy was previously observed to contain approximately 1,251 patient folders. This count, along with file completeness and mask availability, will be verified through an automated dataset audit before training.

The dataset is expected to contain four MRI modalities:

- **T1n:** Native T1-weighted MRI.
- **T1c:** Contrast-enhanced T1-weighted MRI.
- **T2w:** T2-weighted MRI.
- **T2f:** T2-FLAIR MRI.

The segmentation masks will be inspected to confirm the actual label values and their mapping to tumor regions. Label definitions will follow the verified dataset documentation rather than assumptions based on other BraTS versions.

### 7.2 Pilot dataset

The first experiment will use approximately 50–100 labelled patients.

This subset will be used to:

- Test the preprocessing pipeline.
- Verify MRI and mask alignment.
- Measure GPU memory requirements.
- Establish a working training and evaluation process.
- Identify suitable patch dimensions and model settings.

This is an initial feasibility target, not a final statistically justified sample size. The final experimental scale will depend on training stability, available computation, data variability, and supervisor guidance.

### 7.3 Training, validation, and testing

Patients will be divided into separate training, validation, and test groups.

An initial proposed split is:

- Training: 70%.
- Validation: 15%.
- Testing: 15%.

All splits will be performed at the patient level. MRI slices or patches from the same patient must not appear in different splits.

The validation set will be used for model selection and parameter tuning. The test set will be reserved for final evaluation.

The separately downloaded BraTS validation data appears to lack reference segmentation masks. Unless valid reference labels are available under the relevant data-use terms, these cases will not be used to calculate supervised metrics such as Dice or HD95.

### 7.4 Data-use requirements

Dataset citation, permitted use, and redistribution requirements will be checked before publication or deployment. MRI data will not be placed in a public repository or uploaded to a public application unless the applicable terms permit it.

## 8. Proposed Methodology

### Phase 1: Literature Review and Dataset Audit

The first phase will review relevant research on:

- Multimodal brain tumor segmentation.
- Compact 3D U-Net architectures.
- Uncertainty estimation in medical image segmentation.
- Uncertainty-based error detection and evaluation.

The dataset audit will verify the presence of modalities and masks, image dimensions, spacing, orientation, image-mask alignment, label values, missing files, and patient identifiers.

A machine-readable manifest will be generated to document the dataset and exclusions.

**Expected output:** Literature review, dataset audit, and finalized experimental protocol.

### Phase 2: Preprocessing

MRI volumes and segmentation masks will be loaded using suitable medical-imaging tools, such as MONAI and NiBabel.

The preprocessing pipeline will include:

1. Checking image and segmentation alignment.
2. Verifying orientation and voxel spacing.
3. Applying consistent intensity normalization.
4. Preparing MRI volumes and masks for patch-based training.
5. Applying suitable data augmentation to training cases only.

The preprocessing decisions will be documented so that the experiments can be reproduced.

**Expected output:** A validated preprocessing pipeline.

### Phase 3: Baseline 3D U-Net

A compact 3D U-Net will be implemented using PyTorch and MONAI.

The model will receive the four MRI modalities as input channels and predict the defined tumor segmentation regions.

To accommodate the available hardware, the initial configuration will use:

- Small three-dimensional input patches.
- Batch size of 1.
- A compact network configuration.
- Checkpoint saving and training logs.
- Mixed precision where supported and stable.
- Validation-based checkpoint selection.

The exact patch size and model width will be chosen after testing GPU memory usage.

**Expected output:** A trained baseline model and reproducible training configuration.

### Phase 4: Baseline Evaluation

The baseline model will be evaluated on held-out labelled patients.

The primary metric will be the Dice similarity coefficient.

Additional measurements will include:

- Sensitivity or recall.
- HD95, where the implementation and image geometry support reliable measurement.
- Inference time.
- Peak GPU memory usage.

Results will be reported for the defined tumor regions and across individual patients. Aggregate results alone will not be used to conceal variation or failure cases.

No specific accuracy or Dice score will be promised before experiments are conducted.

**Expected output:** Baseline evaluation results and error analysis.

### Phase 5: Uncertainty Estimation

One uncertainty-estimation method will be selected after reviewing the literature and considering computational cost.

Potential methods include:

- **Test-time augmentation:** compare predictions obtained from appropriate transformations of the same input.
- **Monte Carlo dropout:** obtain multiple predictions by retaining dropout during inference, if suitable for the selected architecture.

The project will initially implement one method rather than attempting an extensive comparison of many techniques.

The selected method will generate an uncertainty map that can be compared with observed segmentation errors.

**Expected output:** An uncertainty-aware inference pipeline.

### Phase 6: Uncertainty Evaluation

This phase will investigate whether uncertainty provides useful information about segmentation reliability.

The evaluation may include:

1. Comparing uncertainty maps with observed segmentation errors.
2. Measuring how well uncertainty ranks incorrect predictions above correct predictions.
3. Using an appropriate ranking metric, such as AUROC or AUPRC, while clearly defining the prediction unit and handling class imbalance.
4. Comparing the selected method against a simple confidence-based baseline.
5. Measuring the additional inference time and memory requirements.

Any thresholds or parameters will be selected using validation data, not the held-out test set.

The research will report the actual findings, even if uncertainty estimation provides only limited improvement.

**Expected output:** A comparative evaluation of uncertainty-based error identification.

## 9. Final Live Web UI/UX Application

A major software deliverable will be a live, interactive web application that demonstrates the trained model and its research outputs.

The interface will make the system understandable to a supervisor, researcher, or technical reviewer without requiring them to run model-training code.

### 9.1 User workflow

The proposed application workflow is:

1. Open the web application.
2. Select a supported MRI case from a permitted demonstration dataset.
3. View the MRI slices.
4. Select or toggle the available MRI modalities.
5. Run the segmentation model.
6. View predicted tumor regions overlaid on the MRI.
7. Display the uncertainty heatmap.
8. Inspect quantitative results and inference time.
9. For labelled evaluation cases, compare predictions with the reference segmentation.
10. Reset the case or export a report if this feature is implemented.

### 9.2 Main interface components

**A. MRI viewer**

- Display axial MRI slices.
- Provide slice navigation.
- Support modality selection.
- Include coronal and sagittal views if time and implementation complexity permit.

**B. Segmentation visualization**

- Overlay predicted tumor regions on MRI slices.
- Use a consistent colour legend.
- Allow segmentation overlays to be enabled or disabled.
- Clearly distinguish predicted masks from reference masks.

**C. Uncertainty visualization**

- Display a heatmap representing the selected uncertainty measure.
- Allow the user to toggle the heatmap.
- Explain that uncertainty represents model ambiguity and is not a diagnosis.

**D. Quantitative results panel**

- Display Dice and sensitivity for labelled evaluation cases.
- Display predicted region volumes where correctly calculated.
- Display inference time and other relevant technical information.
- Explain which results are model predictions and which require reference masks.

**E. User experience**

- Responsive layout.
- Clear labels and readable contrast.
- Loading indicators and progress feedback.
- Useful error messages for invalid or unsupported inputs.
- A simple reset or return-to-case workflow.

### 9.3 Proposed technical architecture

**Model layer:** Python, PyTorch, MONAI.

**Backend:** FastAPI for preprocessing, inference, and returning segmentation and uncertainty outputs.

**Frontend:** React, potentially using the existing NeuroScan AI application after its code, dependencies, data handling, and licence have been audited.

**Visualization:** A browser-compatible medical-image viewer selected after verifying support for the required image formats, slice navigation, and overlays.

**Deployment:** Begin with a local demonstration. Public deployment will be considered only if the hosting, privacy, data-use, and compute requirements can be met.

### 9.4 Role of the existing NeuroScan AI project

The existing NeuroScan AI repository and demo may provide a useful application foundation:

- Repository: https://github.com/atleekumaar/brain-tumor-mri-classifier
- Demo: https://brain-tumor-mri-classifier-gamma.vercel.app/

Its six sample MRI cases can help test the interface and inference pipeline, but they are not sufficient as the main training or evaluation dataset.

The existing model's reported performance will not be treated as independently verified. The thesis will report results from the model and evaluation protocol actually used in this research.

### 9.5 Responsible presentation

The application will be presented as an academic research prototype, not a clinically validated diagnostic tool.

Predicted volumes and segmentation masks will not be presented as clinically approved measurements. The interface will clearly distinguish predictions, uncertainty estimates, and ground-truth reference masks.

**Expected output:** A working live web UI/UX demonstration integrated with the evaluated model.

## 10. Hardware and Computational Feasibility

The project will begin on the existing Dell Precision 5550 with an NVIDIA Quadro T2000 Max-Q GPU containing 4 GB VRAM.

The hardware is constrained for full-volume 3D medical imaging, but it can be used to develop the pipeline and test compact patch-based experiments.

The project will manage computation through:

- A small initial patient subset.
- Compact model architecture.
- Small 3D patches.
- Batch size 1 initially.
- GPU memory monitoring.
- Regular checkpoint saving.
- Efficient data loading and preprocessing.
- Cloud NVIDIA GPU use only if a particular experiment exceeds local hardware limits and additional resources are available.

The project does not require purchasing a new Mac mini or workstation before feasibility has been tested. A pilot experiment will determine the practical training configuration.

## 11. Experimental Design and Reproducibility

The following details will be recorded:

- Dataset version and permitted-use terms.
- Patient identifiers and split manifest.
- Preprocessing and augmentation configuration.
- Model architecture and parameter count.
- Optimizer, learning rate, patch size, batch size, and training duration.
- Random seeds and software versions.
- Hardware, memory use, and training time.
- Model-selection and checkpoint-selection criteria.
- Segmentation metric definitions.
- Uncertainty method and error-identification evaluation.

At least one baseline experiment will be completed before uncertainty estimation is introduced. Additional random-seed experiments will be conducted if computational resources permit.

## 12. Expected Contributions

The expected project outputs are:

1. A reproducible, resource-efficient multimodal brain tumor segmentation pipeline.
2. An evaluated compact 3D U-Net baseline.
3. An empirical investigation of whether uncertainty estimates help identify unreliable segmentation predictions.
4. A comparison with a clearly defined baseline.
5. A live web application for MRI visualization, segmentation overlays, uncertainty maps, and quantitative results.
6. A documented research pipeline and final thesis report.

These are proposed contributions, not guaranteed findings. The project will report its limitations and negative or inconclusive results honestly.

## 13. Scope and Limitations

### Included in the proposed project

- Multimodal brain MRI segmentation.
- Compact 3D U-Net.
- One uncertainty-estimation method.
- Patient-level held-out evaluation.
- Error analysis and reproducibility documentation.
- Live web UI/UX demonstration.

### Outside the primary scope

- Clinical deployment.
- Clinical diagnosis or treatment recommendations.
- Prospective clinical validation.
- Training a large foundation model from scratch.
- Exhaustive evaluation of every segmentation architecture or uncertainty method.
- Full hospital information-system integration.
- Guaranteed real-time inference for arbitrary MRI volumes.

## 14. Proposed Timeline

The following is an indicative 16-week plan and should be adapted to the university's thesis schedule.

| Weeks | Activities | Deliverable |
|---|---|---|
| 1–2 | Literature review and supervisor discussion | Refined research question |
| 3–4 | Dataset audit, labels, patient split, preprocessing | Verified data pipeline |
| 5–7 | Compact 3D U-Net implementation and pilot training | Baseline checkpoint |
| 8–9 | Held-out baseline evaluation and error analysis | Baseline results |
| 10–11 | Implement selected uncertainty method | Uncertainty outputs |
| 12–13 | Evaluate uncertainty-based error identification | Comparative results |
| 14–15 | Integrate model into the live web application | Working UI/UX prototype |
| 16 | Final analysis, writing, and presentation | Thesis submission package |

If the experiments require additional time, priority will be given to a sound baseline and rigorous evaluation rather than unnecessary interface features.

## 15. Success Criteria

The project will be considered successful if it produces:

- A verified dataset audit and patient-level data split.
- A reproducible baseline training and evaluation pipeline.
- Segmentation results measured on held-out labelled patients.
- A transparent experiment evaluating uncertainty-based error identification.
- A working web application showing MRI, segmentation, and uncertainty.
- A clear account of limitations and reproducibility requirements.

A particular Dice score or performance improvement will not be guaranteed in advance.

## 16. Ethical and Responsible Use

MRI data will be handled according to applicable dataset terms and institutional requirements. Only permitted data will be included in demonstrations or shared publicly.

The application will clearly state that its outputs are research predictions and not medical advice. Clinical use would require further validation, appropriate approvals, and specialist oversight.

## 17. Starting Resources

The following resources will support the initial implementation and literature review:

- **BraTS 2023 GLI:** Verify the official dataset documentation, label mapping, citation requirements, and permitted use.
- **MONAI:** https://monai.io/
- **MONAI documentation:** https://docs.monai.io/
- **PyTorch:** https://pytorch.org/docs/stable/
- **NeuroScan AI repository:** https://github.com/atleekumaar/brain-tumor-mri-classifier
- **NeuroScan AI demo:** https://brain-tumor-mri-classifier-gamma.vercel.app/

These are starting resources, not a complete literature review. The precise research gap and novelty must be established by examining relevant publications.

## 18. Questions for Supervisor Discussion

1. Is uncertainty-aware error identification a suitable research direction for the Master's thesis?
2. Which uncertainty-estimation method and primary evaluation metric should be prioritized?
3. Is the proposed pilot and patient-level evaluation protocol appropriate, and what final sample size should be targeted?
4. Should an external labelled dataset be considered if a compatible dataset with appropriate permissions is available?
5. What are the programme's expectations for research novelty, publication, and software demonstration?

---

## Summary

This project proposes a compact 3D U-Net for multimodal brain tumor MRI segmentation and investigates whether uncertainty estimates can help identify unreliable predictions. The experiments will begin on an existing Dell Precision 5550 using memory-efficient MRI patches and a small pilot subset. Model performance will be assessed on held-out labelled patients using documented segmentation metrics, followed by a focused uncertainty-evaluation experiment.

The final deliverable will include a live web application that presents MRI slices, segmentation overlays, uncertainty maps, and quantitative evaluation results. The application will support research demonstration and inspection, while clearly communicating that it is not a clinically validated diagnostic system.

The research gap, final sample size, uncertainty method, and experimental protocol will be finalized through literature review and supervisor feedback.