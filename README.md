# Lung_Cancer_3D_CNN_ML_Model
A small 3D convolutional neural network that classifies lung nodule CT volumes as benign or malignant, trained on NoduleMNIST3D. This is my first project on volumetric (3D) data, built to practice Conv3d layers, 5D tensors, and evaluation on imbalanced data.  This is a learning project, not a clinical tool.

## Contents

| File | What it is |
|---|---|
| `lung_cancer_3D_image_classifier.py` | Data loading, 3D CNN, training with early stopping, evaluation, and cutoff selection |

## Data

[NoduleMNIST3D](https://medmnist.com/) from the MedMNIST collection: 1,633 small 3D CT patches of lung nodules, each 28×28×28 voxels with one channel, already scaled to the 0-1 range, with a fixed split.

| Split | Volumes | Benign | Malignant | Always-benign baseline |
|---|---|---|---|---|
| Train | 1,158 | 863 | 295 | 0.745 |
| Validation | 165 | 123 | 42 | 0.745 |
| Test | 310 | 246 | 64 | 0.794 |

Labels: `0` = benign, `1` = malignant (the opposite of my 2D BreastMNIST project, which matters when computing per-class rates). About a quarter of the volumes are malignant, so accuracy is misleading, and I report the fraction of malignant volumes caught separately, plus AUC.

## Method

- Batches of 32 through `DataLoader`, volumes converted from `float64` to `float32`, batch shape `(32, 1, 28, 28, 28)`
- 3D CNN with 9,185 parameters:
  - `Conv3d(1, 8, 3, padding=1)` → ReLU → `MaxPool3d(2)` (28³ → 14³)
  - `Conv3d(8, 16, 3, padding=1)` → ReLU → `MaxPool3d(2)` (14³ → 7³)
  - flatten (16 × 7 × 7 × 7 = 5,488 features) → `Linear(5488, 1)`
- `BCEWithLogitsLoss`, Adam with learning rate 0.001, 20 epochs
- The epoch with the lowest validation loss is kept (early stopping by saving the best weights)
- The decision cutoff is chosen on the validation set (maximizing the sum of the two class rates) and then applied once to the test set

About 60% of the parameters sit in the final linear layer (5,489 of 9,185), which is where the model has most room to memorize.

## Results

All numbers are from single runs of the same code with different random starting weights. The first run did not record its best epoch.

| Run | Best epoch | Test acc. | Test AUC | Test malignant caught (of 64) | Test benign caught (of 246) |
|---|---|---|---|---|---|
| A | not recorded | 0.848 | 0.884 | 0.688 (44) | 0.890 (219) |
| B | 10 | 0.861 | 0.887 | 0.641 (41) | 0.919 (226) |
| C | 3 | 0.845 | 0.834 | 0.516 (33) | 0.931 (229) |

**Moving the cutoff.** Runs B and C also compared the default 0.5 against a cutoff chosen on the validation set:

| Run | Cutoff | Test acc. | Malignant caught | Benign caught |
|---|---|---|---|---|
| B | 0.5 | 0.861 | 0.641 (41/64) | 0.919 (226/246) |
| B | 0.221 | 0.794 | 0.859 (55/64) | 0.776 (191/246) |
| C | 0.5 | 0.845 | 0.516 (33/64) | 0.931 (229/246) |
| C | 0.263 | 0.765 | 0.797 (51/64) | 0.756 (186/246) |

**Overfitting.** In an earlier 100-epoch run, training loss kept falling (0.342 at epoch 10 to 0.0007 at epoch 100) while validation loss rose from about 0.37 to 1.46. The best validation loss (0.3635) came at epoch 9, so the model memorized the 1,158 training volumes within a few dozen epochs.

## What this shows

- The model uses the volume content: test AUC is 0.83-0.89 across runs, and its validation loss (about 0.37) is well below the roughly 0.57 loss of a model that only knows the class proportions.
- At the default 0.5 cutoff it misses a large share of malignant volumes (it catches 52-69% of them on test).
- A lower cutoff catches many more malignant volumes (80-86%) at the cost of flagging more benign ones. The chosen cutoffs (0.221 and 0.263) sit close to the 25.5% malignant fraction of the training set, which fits the idea that the model's scores are pulled low by the class imbalance. Accuracy at those cutoffs (0.794 and 0.765) is no better than always predicting benign, which shows why accuracy is the wrong measure here, and whether the trade is worth making depends on how costly a missed malignant nodule is compared with an unnecessary follow-up.
- AUC does not change with the cutoff, so moving it trades one kind of error for the other without making the model any better at separating the classes.

## What I learned

- How `Conv3d` and `MaxPool3d` change tensor shapes, why a 3D layer has about three times the weights of its 2D version, and how quickly activations and parameter counts grow in 3D
- That a data transform built for 2D images (`ToTensor`) does not work on 3D volumes, and that `float64` data needs converting to `float32`
- Overfitting is quick on a small 3D dataset, and early stopping on a validation set limits it
- Checking an evaluation function: a bug (a period instead of a comma in a `for` loop) made all three sets report identical results. Printing the number of samples scored (`len(prob)` and the confusion-matrix total) catches this kind of mistake immediately, and results that look too identical or too round deserve suspicion
- Label direction matters: with `1` as malignant, the malignant rate comes from the second row of the confusion matrix

## Limitations

- Results are single runs, and the runs differ a lot (test AUC 0.834 vs 0.887). Part of this comes from the best epoch being chosen by a validation loss that is nearly flat from epoch 3 to epoch 10 (0.3694 vs 0.3702), so the chosen epoch jumps around between runs. Averaging over several seeds would be the more honest comparison, and I did not do it.
- The validation set has only 42 malignant volumes and the test set 64, so one volume is 1.6-2.4 percentage points of the malignant rate, and the chosen cutoff is itself noisy.
- I looked at test results several times while experimenting, so they are not a perfectly untouched estimate.
- The volumes are tiny (28×28×28), and the model has no data augmentation, dropout, or other regularization.
- No external validation.

## Possible next steps

- Random 3D flips and rotations on the training volumes
- Dropout or a smaller final layer to reduce memorization
- Average over several seeds, or train for a fixed number of epochs
- A 3D autoencoder on the same volumes, with clustering of the learned embeddings

## How to run

**Requirements:** Python 3, `torch`, `medmnist`, `scikit-learn`, `numpy`

```
pip install torch medmnist scikit-learn numpy
python lung_cancer_3D_image_classifier.py
```

The dataset downloads automatically to `~/.medmnist` the first time.

**If the download fails with `CERTIFICATE_VERIFY_FAILED` (macOS, Python from python.org):** run the "Install Certificates" script that comes with your Python install, or download the file manually:

```
mkdir -p ~/.medmnist
curl -L -o ~/.medmnist/nodulemnist3d.npz "https://zenodo.org/records/10519652/files/nodulemnist3d.npz?download=1"
md5 ~/.medmnist/nodulemnist3d.npz
```

The checksum should be `8755a7e9e05a4d9ce80a24c3e7a256f3`.

## Data source

Yang et al., MedMNIST v2. NoduleMNIST3D is derived from the LIDC-IDRI lung CT dataset.
