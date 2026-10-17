# System overview

## Pipeline in words
BraTS case (T1n, T1c, T2w, T2f + labels) -> audit and fixed patient split -> z-score normalise and crop -> train compact 3D U-Net on random patches -> sliding-window inference with flip TTA -> mean probability and entropy map -> evaluation (Dice, HD95, error-detection metrics) -> results files -> thesis tables and the web demo.

Single-pass entropy from the same network is the baseline.

## Threats to validity (running list)
- One dataset (BraTS 2023 GLI), no external validation.
- One architecture and one uncertainty family; MC dropout only if time permits.
- Small network on small patches may segment poorly, which limits error analysis.
- TTA flips may be correlated with the model's own symmetry, so uncertainty may be low even when wrong.
- Local BraTS label mapping must be verified; a wrong mapping would invalidate all results.
- Multiple seeds depend on compute budget.
- Hyperparameters tuned only on validation data; test set used once.
