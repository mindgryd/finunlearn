# Colab GPU wave

The CPU experiments (calibration, SISA, LiRA, timing) run from the main repo. This folder holds the two pieces that want a GPU: TabPFN and a larger neural net.

## Run on Colab

1. Open https://colab.research.google.com, new notebook.
2. Runtime, Change runtime type, set Hardware accelerator to GPU.
3. Upload `gpu_wave.py` (Files panel, or the upload cell below).
4. In a cell:

```
!pip install -q tabpfn torch scikit-learn ucimlrepo pandas numpy
!python gpu_wave.py
```

## What it reports

- TabPFN as a base model on Taiwan. TabPFN unlearning is exact because deletion just drops rows from its context, so this checks whether an exact-unlearning model stays calibrated, and whether the recalibration fix still helps.
- A larger torch MLP (256-128) with finetune-forget and neggrad unlearning, plus the recalibration fix, to see whether the tree-model calibration findings hold at larger neural scale.

Both print AUC and ECE per method, to compare against the CPU results in `results/`.
