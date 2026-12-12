# Arabic Handwritten Letter Recognition with a CNN

We re-implement the CNN of **Altwaijry & Al-Turaiki (2021), "Arabic handwriting recognition system using convolutional neural network"** ([*Neural Computing and Applications* 33, 2249–2261](https://doi.org/10.1007/s00521-020-05070-8)) and train it on a new dataset, **AHAWP**. We compare it with an MLP baseline, and then improve the model: we choose the improvement on validation data, run it with 3 seeds, and test it on the paper's own dataset (**Hijja**). A Gradio demo lets you draw a letter and see the prediction.

Deep Learning course project · Faculty of Computers & Artificial Intelligence, Capital University

---

## Results

### AHAWP (our new dataset, 18 letters): test set

| Model | Runs | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Parameters |
|---|---|---|---|---|---|---|
| Baseline MLP | 1 (seed 42) | 73.41 | 73.62 | 73.41 | 73.38 | 297,618 |
| Paper CNN, ours (notebook 03) | 1 (seed 42) | 94.06 | 94.12 | 94.06 | 94.07 | 5,099,026 |
| Paper CNN, ours (notebook 04) | mean ± std of 3 seeds | 94.02 ± 0.16 | 94.09 ± 0.19 | 94.02 ± 0.16 | 94.02 ± 0.17 | 5,099,026 |
| **Improved CNN, ours (bonus)** | mean ± std of 3 seeds | **97.47 ± 0.12** | 97.49 ± 0.13 | 97.47 ± 0.12 | 97.47 ± 0.12 | 1,182,162 |

### Hijja (the paper's dataset, 29 classes): test set

| Model | Runs | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|
| Paper CNN, **published** | best of 10 | 88.00 | 87.88 | 87.81 | 87.80 |
| Paper CNN, ours | mean ± std of 3 seeds | 84.05 ± 0.21 | 85.06 ± 0.41 | 84.05 ± 0.21 | 84.17 ± 0.19 |
| **Improved CNN, ours (bonus)** | mean ± std of 3 seeds | **92.94 ± 0.11** | 92.98 ± 0.11 | 92.94 ± 0.11 | 92.94 ± 0.11 |

- On AHAWP, the paper's CNN beats the MLP baseline by about **20.6 points**.
- Our improved CNN adds **+3.45 points on AHAWP** and **+8.89 points on Hijja** over our implementation of the paper's model, with 77% fewer parameters.
- On Hijja, the improved CNN's **mean of 3 runs (92.94%) is 4.94 points above the paper's best of 10 runs (88.00%)**. Its weakest run (92.83%) is also above it.
- Precision, recall and F1 are averaged over classes weighted by class size, as in the paper.

The full report is in [`report/report.pdf`](report/report.pdf) and the slides are in [`presentation/`](presentation/).

---

## The paper in brief

| | |
|---|---|
| Task | Offline recognition of isolated handwritten Arabic letters (one 32×32 grayscale image → one letter) |
| Datasets | **Hijja**, introduced by the paper: 47,434 letters by 591 children aged 7–12 (Riyadh), 29 classes. **AHCD**: 16,800 letters by 60 adults, 28 classes |
| Model | 3 conv blocks (64, 128, 256 filters of 3×3; ReLU; 2×2 max-pooling; local response normalization) → flatten (4,096) → Dense 1024 → Dense 512 (80% dropout) → softmax |
| Training | Adam, learning rate 0.001, categorical cross-entropy, 30 epochs, 60/20/20 train/validation/test split |
| Results | Each experiment run 10 times, best run reported. Hijja: 88% accuracy (F1 87.8%). AHCD: 97% accuracy (F1 96.73%). Both beat the CNN-for-AHCD model they compare with (80% and 93.84%) |

---

## Datasets

| | AHAWP (main) | Hijja (bonus) |
|---|---|---|
| Original source | [Mendeley Data, doi:10.17632/2h76672znt](https://data.mendeley.com/datasets/2h76672znt/1), file `isolated_alphabets_per_alphabet.zip` | [github.com/israksu/Hijja2](https://github.com/israksu/Hijja2) |
| Copy used on Kaggle | [maynassersharaf/ahawp-alphabets-no-lamalif](https://www.kaggle.com/datasets/maynassersharaf/ahawp-alphabets-no-lamalif) | [maynassersharaf/hijja2](https://www.kaggle.com/datasets/maynassersharaf/hijja2) |
| Writers | 82 adults | 591 children aged 7–12 |
| Images used | 52,376 PNG scans | 47,434 (CSV, already 32×32) |
| Classes | 18 letters | 29 (28 letters + hamza) |
| Train / validation / test | 31,425 / 10,475 / 10,476 | 28,449 / 9,484 / 9,501 |
| How it is split | stratified 60/20/20, seed 42 | the authors' published train and test files; 25% of their train file is our validation set (stratified, seed 42) |

**From 65 folders to 18 classes (AHAWP):**
- The original files have one folder per letter form, for example `feh_begin`, `feh_middle`, `feh_end`, `feh_regular`.
- We drop **lam-alif** (820 images): it is two letters joined, and Hijja has no such class.
- The remaining 64 forms are merged into 18 letters: ain, alif, beh, dal, feh, heh, jeem, kaf, lam, meem, noon, qaf, raa, sad, seen, tah, waw, yaa. Alif with hamza counts as alif, as in Hijja.
- AHAWP has one class per basic letter shape. Letters that differ from these only by their dots (ت, ث next to ب) are not in the dataset.
- 3 images are blank after preprocessing and are removed before the split.

The data is **not stored in this repository** (the arrays are about 400 MB). Notebook 01 rebuilds them from the links above.

---

## Repository layout

```
arabic-handwriting-cnn/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01-preprocessing.ipynb   # AHAWP → 32×32 arrays + split; Hijja split
│   ├── 02-baseline-mlp.ipynb    # MLP baseline
│   ├── 03-paper-cnn.ipynb       # the paper's CNN on AHAWP + results table
│   ├── 04-bonus-ahawp.ipynb     # 3 models × 3 seeds, choose on validation, test once
│   ├── 05-bonus-hijja.ipynb     # paper CNN vs improved CNN on Hijja, per-letter results vs the paper
│   └── 06-demo.ipynb            # Gradio drawing app
├── results/                     # CSV, JSON and PNG outputs of each notebook
│   ├── 02-baseline-mlp/
│   ├── 03-paper-cnn/
│   ├── 04-bonus-ahawp/
│   └── 05-bonus-hijja/
├── report/
│   └── report.pdf
└── presentation/
    └── presentation.pdf
```

---

## How to run

The notebooks run on **Kaggle**. Each one reads the saved output of earlier notebooks through *Add input → Notebook output*, so run them **in order**.

| # | Notebook | Kaggle | Attach as input | Accelerator | Time |
|---|---|---|---|---|---|
| 01 | Preprocessing | [01-preprocessing](https://www.kaggle.com/code/maynassersharaf/01-preprocessing) | datasets `ahawp-alphabets-no-lamalif`, `hijja2` | none (CPU) | a few minutes |
| 02 | Baseline MLP | [02-baseline-mlp](https://www.kaggle.com/code/maynassersharaf/02-baseline-mlp) | notebook 01 | GPU T4 | about 1 min |
| 03 | Paper CNN | [03-paper-cnn](https://www.kaggle.com/code/maynassersharaf/03-paper-cnn) | notebooks 01, 02 | GPU T4 | about 3 min |
| 04 | Bonus on AHAWP | [ahawp-improv](https://www.kaggle.com/code/maynassersharaf/ahawp-improv) | notebook 01 | GPU T4 | about 30 min (9 runs) |
| 05 | Bonus on Hijja | [hijja-improv](https://www.kaggle.com/code/maynassersharaf/hijja-improv) | notebook 01 | GPU T4 | about 20 min (6 runs) |
| 06 | Demo | [06-gradi-demo](https://www.kaggle.com/code/maynassersharaf/06-gradi-demo) | notebooks 01, 04, 05 | none (CPU) | seconds |

**On Kaggle:**
1. Open the notebook and *Add input* the datasets or notebooks in the table.
2. Choose the accelerator, then **Save & Run All**.
3. When an earlier notebook changes, update it in the later notebook's *Input* panel before rerunning. Kaggle keeps the version you first attached.

**On your own machine:**
1. `pip install -r requirements.txt` (Python 3.10 or newer).
2. Download the datasets from the links above.
3. Change the path constants at the top of each notebook (`INPUT_DIR`, `HIJJA_DIR`, `DATA_DIR`, `RESULTS_DIR`, `WEIGHTS_PATH`) to your folders.
4. Run the notebooks in order. A GPU is recommended for 03–05.

To start from the **original Mendeley files**, point `INPUT_DIR` in notebook 01 at the unzipped `isolated_alphabets_per_alphabet` folder; the notebook drops lam-alif itself.

**Seeds.** Split: 42. Notebooks 02 and 03: 42. Bonus runs: 42, 67 and 2026. `keras.utils.set_random_seed` fixes the Python, NumPy and TensorFlow generators. Some GPU operations are not deterministic, so a rerun can differ by a few tenths of a percent; this is why the bonus reports the mean of 3 seeds.

---

## Preprocessing (notebook 01)

Every AHAWP scan becomes a 32×32 image with bright ink on a black background, the same format as Hijja:

1. Read the PNG in grayscale (OpenCV).
2. Crop to the ink (pixels darker than 240) with an 8-pixel margin.
3. Pad to a square with white, so the letter is not stretched.
4. Resize to 32×32 with area interpolation.
5. Scale to 0–1 and invert. A 0.05 cutoff removes faint background, and each image is stretched so its brightest ink pixel is 1.
6. Remove the 3 blank images, then split 60/20/20 (stratified, seed 42).

Hijja is already 32×32 white-on-black: we divide by 255 and shift labels from 1–29 to 0–28.

---

## The paper's model (notebook 03)

| Layer | Output | Parameters |
|---|---|---|
| Input | 32×32×1 | 0 |
| Conv 64, 3×3, same, ReLU → MaxPool 2×2 → LRN | 16×16×64 | 640 |
| Conv 128, 3×3, same, ReLU → MaxPool 2×2 → LRN | 8×8×128 | 73,856 |
| Conv 256, 3×3, same, ReLU → MaxPool 2×2 → LRN | 4×4×256 | 295,168 |
| Flatten (the paper's "4096 neuron" layer) → Dropout 0.8 | 4,096 | 0 |
| Dense 1024, ReLU → Dropout 0.8 | 1,024 | 4,195,328 |
| Dense 512, ReLU → Dropout 0.8 | 512 | 524,800 |
| Dense 18, softmax | 18 | 9,234 |
| **Total** | | **5,099,026** |

| Hyperparameter | Paper | Ours |
|---|---|---|
| Optimizer, learning rate | Adam, 0.001 | Adam, 0.001 |
| Loss | categorical cross-entropy | sparse categorical cross-entropy (the same loss with integer labels) |
| Epochs | 30 | 30, keeping the epoch with the best validation accuracy |
| Batch size | not given | 64 |
| Dropout | "80% dropout rate" on the fully connected layers | `Dropout(0.8)` after Flatten, Dense 1024 and Dense 512 |
| LRN settings | not given (cites AlexNet) | AlexNet's: `depth_radius=2, bias=2, alpha=1e-4, beta=0.75` |
| Split | 60/20/20 | 60/20/20, stratified, seed 42 |
| Reported | best of 10 runs | one run (03) and mean ± std of 3 seeds (04, 05) |

**Where the paper is unclear, and what we chose:**
- **No batch normalization.** Section 5.2 mentions batch normalization once in its overview. The layer-by-layer description and Figure 5 show only LRN after each pooling, so we follow those.
- **"4096 neuron" layer.** This is the flattened 4×4×256 tensor, as drawn in Figure 5.
- **Dropout 0.8** means 80% of units are dropped (Keras `Dropout(0.8)`). This is the literal reading; the report discusses the other one (keep 80%).

---

## Bonus: the improved model (notebooks 04–05)

| Model | Change from the paper's CNN | Parameters | AHAWP validation (%) |
|---|---|---|---|
| Original_CNN | none | 5,099,026 | 94.36 ± 0.09 |
| GAP_CNN | head → GlobalAveragePooling → Dropout 0.3 → Dense 128 → Dropout 0.3 | 404,882 | 95.11 ± 0.09 |
| **Improved_CNN** (chosen) | two 3×3 convs per block; BatchNorm instead of LRN; dropout 0.2/0.25/0.25 after pooling; GAP head; ReduceLROnPlateau (halve the learning rate after 3 epochs without improvement) | 1,182,162 | **97.57 ± 0.05** |

**How we tested it (guidelines, section 9):**
- Same data and split for all three models, 3 seeds each (42, 67, 2026).
- The model is chosen on **mean validation accuracy**. The test set is loaded only after the choice, and only Original_CNN and the chosen model are tested.
- Both are then trained on **Hijja**, the paper's dataset, to compare with the paper's published result. Notebook 05 also compares precision, recall and F1 **for each letter** with the paper's Table 3.

**Why it helps (details in the report, section 7):**
- The paper's 80%-dropout head holds the model back: its training accuracy stays below its validation accuracy.
- BatchNorm and two convolutions per block learn stroke shapes faster and in more detail.
- The GAP head removes 4.7 million weights and makes the model less sensitive to where a stroke is.
- The learning-rate schedule fine-tunes the last epochs.

---

## Demo (notebook 06)

A Gradio page with a drawing canvas:
- Draw one Arabic letter and choose a model: **AHAWP (18 letters)** from notebook 04 or **Hijja (29 letters)** from notebook 05. Both are `Improved_CNN`, seed 42.
- The drawing goes through the same crop, pad, resize and invert steps as the AHAWP training images.
- The page shows the three most likely letters with their Arabic characters.

`demo.launch(share=True)` prints a temporary public link (valid for up to a week).

---

## Team

| Member | Part |
|---|---|
| | 01 Preprocessing |
| | 02 Baseline MLP |
| | 03 Paper CNN |
| | 04 Bonus on AHAWP |
| | 05 Bonus on Hijja |
| | 06 Demo, README |

---

## References

1. N. Altwaijry, I. Al-Turaiki. Arabic handwriting recognition system using convolutional neural network. *Neural Computing and Applications* 33, 2249–2261 (2021). [doi:10.1007/s00521-020-05070-8](https://doi.org/10.1007/s00521-020-05070-8)
2. M. A. Khan. Arabic handwritten alphabets, words and paragraphs per user (AHAWP) dataset. *Data in Brief* 41, 107947 (2022).
3. Hijja dataset: [github.com/israksu/Hijja2](https://github.com/israksu/Hijja2)
4. A. Krizhevsky, I. Sutskever, G. E. Hinton. ImageNet classification with deep convolutional neural networks. NeurIPS 2012 (LRN settings).
5. N. Srivastava et al. Dropout: a simple way to prevent neural networks from overfitting. *JMLR* 15 (2014).
