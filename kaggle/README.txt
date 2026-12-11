# Kaggle automation files — FA23-BCS-069

This folder contains the Kaggle script-mode kernel for PDC Assignment 2.

## Files
- train.py: Automated initial and incremental model training.
- kernel-metadata.json: Kaggle kernel configuration.

## Required Kaggle input datasets
The metadata expects these datasets:
- dansbecker/food-101 (public Food-101 dataset)
- muazamnazar/food101-batches (private dataset containing batch_XX.csv files)
- muazamnazar/food101-checkpoints (private dataset containing model.pt and metrics.json)

Both private datasets must exist on Kaggle and be accessible to the account
that owns this kernel.

## Data splitting
The training script automatically generates the deterministic 70/20/10 split
using the assignment seed (1566553329). Jenkins does not need to copy
train.txt or test.txt into Kaggle.

## Initial checkpoint
Upload the current production files from the repository's app folder:
- app/model.pt
- app/metrics.json

These files must be included in the private food101-checkpoints dataset.

## Training behavior
- Initial run: trains the ImageNet-pretrained ResNet50 model.
- Incremental runs: load the existing checkpoint and train using the new batch
  plus randomly selected training images.
- Evaluation uses the fixed test split.
- The script saves model.pt, metrics.json, and training_history.json
  to /kaggle/working.

The script preserves the previous GPU count and training time metrics.
