# xct-segmentation-code

This repository contains the code used for the multi-domain XCT composite segmentation experiments.

## Contents
- `Composite_Segmentation_verison_1.0.ipynb`: main training/evaluation notebook
- `appendix/`: scripts for the additional analyses in the appendices of the paper
  - `appendixE_inference_time.py`: inference time and peak GPU memory of the five networks (Table E1)
  - `appendixF_common.py`: shared data loading, loss and evaluation helpers for Appendix F
  - `appendixF_block_split.py`: within-scan block split with gaps of 100 slices (Table F1)
  - `appendixF_random_5fold.py`: random slice five-fold cross-validation (Table F2)
- `requirements.txt`: minimal Python dependencies

## Setup
Run: `pip install -r requirements.txt`

**Note (PyTorch):** Installing PyTorch depends on your OS/CUDA. If `torch` installation fails, install PyTorch using the official selector and then install the remaining packages.

## Dataset
The dataset is **not included** in this repository.

Dataset DOI/link: https://doi.org/10.5281/zenodo.18751260

This DOI always resolves to the latest version of the Zenodo record. Download the dataset ZIP from the link above and set the dataset path inside the notebook (Cell 1).

## Running
Open and run the notebook from top to bottom:
- `Composite_Segmentation_verison_1.0.ipynb`

### Appendix analyses
Run Cell 1 (setup) and Cell 4 (model architectures) of the notebook first, then run the scripts in the same session, for example:

```python
# Appendix E (no data needed)
%run -i appendix/appendixE_inference_time.py

# Appendix F.2: within-scan block split (Table F1)
KF_PROTOCOLS = {"A1": dict(source=["CFRP"], target=[]),
                "A2": dict(source=["FFRP_Autoclave"], target=[]),
                "A3": dict(source=["FFRP_Oven"], target=[])}
%run -i appendix/appendixF_common.py
%run -i appendix/appendixF_block_split.py

# Appendix F.3: random slice five-fold cross-validation (Table F2)
KF_PROTOCOLS = {"A2": dict(source=["FFRP_Autoclave"], target=[]),
                "A1": dict(source=["CFRP"], target=[])}
%run -i appendix/appendixF_common.py
%run -i appendix/appendixF_random_5fold.py
```

The Appendix F scripts read the extracted dataset folder (`DATASET_DIR` with the sub-folders `CFRP`, `FFRP_Autoclave` and `FFRP_Oven`), store each scan once as a memory-mapped array, and write their results to `RESULTS_ROOT/appendix_F`. Runs are resumable: a checkpoint is written after every epoch.

## License
MIT License. See `LICENSE`.
