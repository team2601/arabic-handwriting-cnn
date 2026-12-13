# Arabic Handwritten Letter Recognition with a CNN

We re-implement the CNN of **Altwaijry & Al-Turaiki (2021), "Arabic handwriting recognition system using convolutional neural network"** ([*Neural Computing and Applications* 33, 2249–2261](https://doi.org/10.1007/s00521-020-05070-8)) and train it on a new dataset, **AHAWP**. We compare it with an MLP baseline, test two readings of the paper's dropout on the paper's own dataset (**Hijja**), and build an improved CNN that beats the paper's published result on Hijja. A Gradio demo lets you draw a letter and see the prediction.

Deep Learning course project · Faculty of Computers & Artificial Intelligence, Capital University

---

## Results

### AHAWP (our new dataset, 18 letters), test set

| Model | Notebook | Runs | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Parameters |
|---|---|---|---|---|---|---|---|
| Baseline MLP | 02 | seed 42 | 73.41 | 73.62 | 73.41 | 73.38 | 297,618 |
| Paper CNN, ours | 03 | seed 42 | 93.78 | 93.84 | 93.78 | 93.78 | 5,099,026 |
| Paper CNN, ours | 04 | mean ± std of 3 seeds | 94.02 ± 0.14 | 94.09 ± 0.13 | 94.02 ± 0.14 | 94.01 ± 0.14 | 5,099,026 |
| **Improved CNN, ours** | 04 | mean ± std of 3 seeds | **97.45 ± 0.02** | 97.46 ± 0.02 | 97.45 ± 0.02 | 97.45 ± 0.02 | 1,182,162 |

### Hijja (the paper's dataset, 29 classes), test set

| Model | Notebook | Runs | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|---|
| Paper CNN, **published** | paper | best of 10 | 88.00 | 87.88 | 87.81 | 87.80 |
| Paper CNN, ours, `Dropout(0.8)` (drop 80%) | 05 | mean ± std of 3 seeds | 83.03 ± 0.17 | 84.26 ± 0.22 | 83.03 ± 0.17 | 83.10 ± 0.31 |
| Paper CNN, ours, `Dropout(0.2)` (keep 80%) | 05 | mean ± std of 3 seeds | 87.00 ± 0.22 | 87.19 ± 0.19 | 87.00 ± 0.22 | 86.97 ± 0.25 |
| **Improved CNN, ours** | 05 | mean ± std of 3 seeds | **92.97 ± 0.12** | 93.02 ± 0.12 | 92.97 ± 0.12 | 92.97 ± 0.12 |

**In short:**
- On AHAWP, the paper's CNN beats the MLP baseline by **20.4 points**.
- On Hijja, reading the paper's "80% dropout" as *keep 80%* brings our copy of the paper's model from 83.03% to **87.00%**, within one point of the paper's best-of-10 result.
- Our improved CNN adds **+3.43 points on AHAWP** and **+9.94 points on Hijja** over the paper's model as we first built it, with 77% fewer parameters.
- On Hijja, the improved CNN's **mean of 3 runs (92.97%) is 4.97 points above the paper's best of 10 runs (88.00%)**. Its weakest run (92.83%) is also above it, and its F1 is higher than the paper's on **all 29 letters**.

Precision, recall and F1 are averaged over classes weighted by class size, as in the paper. All numbers come from the notebooks' saved outputs; [`results/summary.csv`](results/summary.csv) collects them.

---

## The paper in brief

| | |
|---|---|
| Task | Offline recognition of isolated handwritten Arabic letters: one 32×32 grayscale image in, one letter out |
| Datasets | **Hijja**, introduced by the paper: 47,434 letters by 591 children aged 7–12 (Riyadh, 2019), 29 classes. **AHCD**: 16,800 letters by 60 adults, 28 classes |
| Model | 3 conv layers (64, 128, 256 filters of 3×3, ReLU), each followed by 2×2 max-pooling and local response normalization → flatten (4,096) → Dense 1024 → Dense 512, "80% dropout rate" on all fully connected layers → softmax |
| Training | Adam, learning rate 0.001, categorical cross-entropy, 30 epochs, 60/20/20 split |
| Results | Each experiment run 10 times, best run reported: 88% on Hijja (F1 87.80%) and 97% on AHCD (F1 96.73%), against 80% and 93.84% for the earlier CNN-for-AHCD model |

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
| Split | stratified 60/20/20, seed 42 | the authors' published train and test files; 25% of their train file is our validation set (stratified, seed 42) |

**From 65 folders to 18 classes (AHAWP):**
- The original files have one folder per letter form, for example `feh_begin`, `feh_middle`, `feh_end`, `feh_regular`.
- We drop **lam-alif** (820 images): it is two letters joined, and Hijja has no such class.
- The other 64 forms are merged into 18 letters: ain, alif, beh, dal, feh, heh, jeem, kaf, lam, meem, noon, qaf, raa, sad, seen, tah, waw, yaa. Alif with hamza counts as alif, as in Hijja.
- AHAWP has one class per basic letter shape. Letters that differ from these only by their dots (ت, ث next to ب) are not in the dataset.
- 3 images are blank after preprocessing and are removed before the split.

The data is **not stored in this repository**; the arrays are about 400 MB. Notebook 01 rebuilds them from the links above.

---

## Repository layout

```
arabic-handwriting-cnn/
├── README.md
├── requirements.txt
├── Notebooks/
│   ├── 01-preprocessing.ipynb   # AHAWP → 32×32 arrays + split; Hijja split
│   ├── 02-baseline-mlp.ipynb    # MLP baseline
│   ├── 03-paper-cnn.ipynb       # the paper's CNN on AHAWP + results table
│   ├── 04-bonus-ahawp.ipynb     # 3 models × 3 seeds, choose on validation, test once
│   ├── 05-bonus-hijja.ipynb     # paper CNN (two dropout readings) vs improved CNN on Hijja; per-letter vs the paper
│   └── 06-demo.ipynb            # Gradio drawing app
├── results/
│   ├── summary.csv              # every test result in this README
│   ├── 02_mlp_per_class.csv
│   ├── 03_paper_cnn_per_class.csv
│   ├── 05_hijja_per_letter.csv  # our models vs the paper's Table 3, letter by letter
│   └── figures/                 # every plot the notebooks draw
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
| 01 | Preprocessing | [mohannadhawash/01-preprocessing](https://www.kaggle.com/code/mohannadhawash/01-preprocessing) | datasets `ahawp-alphabets-no-lamalif`, `hijja2` | none (CPU) | a few minutes |
| 02 | Baseline MLP | [nourhaytham/02-baseline-mlp](https://www.kaggle.com/code/nourhaytham/02-baseline-mlp) | notebook 01 | GPU T4 | about 1 min |
| 03 | Paper CNN | [Kaggle link] | notebooks 01, 02 | GPU T4 | about 3 min |
| 04 | Bonus on AHAWP | [ayaahmed24/04-bonus-ahawp-ipynb](https://www.kaggle.com/code/ayaahmed24/04-bonus-ahawp-ipynb) | notebook 01 | GPU T4 | about 30 min (9 runs) |
| 05 | Bonus on Hijja | [maynassersharaf/05-bonus-hijja](https://www.kaggle.com/code/maynassersharaf/05-bonus-hijja) | notebook 01 | GPU T4 | about 25 min (9 runs) |
| 06 | Demo | [Kaggle link] | notebooks 01, 04, 05 | none (CPU) | seconds |

**On Kaggle:**
1. Open the notebook and *Add input* the datasets or notebooks in the table.
2. Choose the accelerator, then **Save & Run All**.
3. When an earlier notebook changes, update it in the later notebook's *Input* panel before rerunning; Kaggle keeps the version you first attached.

**On your own machine:**
1. `pip install -r requirements.txt` (Python 3.10 or newer).
2. Download the datasets from the links above.
3. Change the path constants at the top of each notebook (`INPUT_DIR`, `HIJJA_DIR`, `DATA_DIR`, `MLP_DIR`, `RESULTS_DIR`, and the `weights` paths in 06) to your folders.
4. Run the notebooks in order. A GPU is recommended for 03–05.

To start from the **original Mendeley files**, point `INPUT_DIR` in notebook 01 at the unzipped `isolated_alphabets_per_alphabet` folder; the notebook drops lam-alif itself.

**Seeds.** Split: 42. Notebooks 02 and 03: 42. Notebooks 04 and 05: 42, 67 and 2026. `keras.utils.set_random_seed` fixes the Python, NumPy and TensorFlow generators. Some GPU operations are not deterministic, so a rerun can differ by a few tenths of a percent (for example, seed 42 of the paper CNN gives 93.78% in 03 and 93.99% in 04); this is why the comparisons use the mean of 3 seeds.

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

```
Input 32×32×1
→ Conv 64, 3×3, same, ReLU → MaxPool 2×2 → LRN       16×16×64     640 weights
→ Conv 128, 3×3, same, ReLU → MaxPool 2×2 → LRN      8×8×128      73,856
→ Conv 256, 3×3, same, ReLU → MaxPool 2×2 → LRN      4×4×256      295,168
→ Flatten (the paper's "4096 neuron" layer) → Dropout 0.8         4,096
→ Dense 1024, ReLU → Dropout 0.8                                  4,195,328
→ Dense 512, ReLU → Dropout 0.8                                   524,800
→ Dense 18, softmax                                               9,234
Total 5,099,026 parameters (5,104,669 with 29 classes)
```

| Hyperparameter | Paper | Ours |
|---|---|---|
| Optimizer, learning rate | Adam, 0.001 | Adam, 0.001 |
| Loss | categorical cross-entropy | sparse categorical cross-entropy (the same loss with integer labels) |
| Epochs | 30 | 30, keeping the epoch with the best validation accuracy |
| Batch size | not given | 64 |
| Dropout | "80% dropout rate" on the fully connected layers | `Dropout(0.8)`; notebook 05 also tests `Dropout(0.2)` |
| LRN settings | not given (cites AlexNet) | AlexNet's: `depth_radius=2, bias=2, alpha=1e-4, beta=0.75` |
| Split | 60/20/20 | 60/20/20, stratified, seed 42 |
| Reported | best of 10 runs | one run (03) and mean ± std of 3 seeds (04, 05) |

**Where the paper is unclear, and what we chose:**
- **No batch normalization.** Section 5.2 mentions batch normalization once in its overview. The layer-by-layer description and Figure 5 show only LRN after each pooling, so we follow those.
- **"4096 neuron" layer.** This is the flattened 4×4×256 tensor, as drawn in Figure 5.
- **Dropout.** Keras `Dropout(0.8)` drops 80% of units, the literal reading. The dropout paper the authors cite uses p as the probability of *keeping* a unit, which would be `Dropout(0.2)`. Notebook 05 runs both on Hijja: 83.03% and 87.00%, against the paper's 88%.

---

## Bonus: the improved model (notebooks 04–05)

```
Input 32×32×1
→ [Conv 64, 3×3, no bias → BatchNorm → ReLU] × 2 → MaxPool 2×2 → Dropout 0.2    16×16×64
→ [Conv 128, 3×3, no bias → BatchNorm → ReLU] × 2 → MaxPool 2×2 → Dropout 0.25  8×8×128
→ [Conv 256, 3×3, no bias → BatchNorm → ReLU] × 2 → MaxPool 2×2 → Dropout 0.25  4×4×256
→ GlobalAveragePooling → Dense 128, ReLU → Dropout 0.3 → Dense 18, softmax
Total 1,182,162 parameters; Adam 0.001 with ReduceLROnPlateau (val loss, factor 0.5, patience 3, min 1e-5)
```

| Model (notebook 04) | Change from the paper's CNN | Parameters | AHAWP validation (%) |
|---|---|---|---|
| Original_CNN | none | 5,099,026 | 94.40 ± 0.16 |
| GAP_CNN | head → GlobalAveragePooling → Dropout 0.3 → Dense 128 → Dropout 0.3 | 404,882 | 95.23 ± 0.15 |
| **Improved_CNN** (chosen) | two 3×3 convs per block; BatchNorm instead of LRN; dropout 0.2/0.25/0.25 after pooling; GAP head; ReduceLROnPlateau | 1,182,162 | **97.68 ± 0.11** |

**How we tested it (guidelines, section 9):**
- Same data and split for all models, 3 seeds each (42, 67, 2026).
- The model is chosen on **mean validation accuracy**. The test set is loaded only after the choice, and only Original_CNN and the chosen model are tested on AHAWP.
- On **Hijja**, the paper's dataset, we train the paper's model with both dropout readings and the improved model, and compare with the paper's published result overall and letter by letter (its Table 3).

**Why it helps (details in the report):**
- The paper's 80%-dropout head holds the model back: its training accuracy stays below its validation accuracy.
- BatchNorm and two convolutions per block learn stroke shapes faster and in more detail.
- The GAP head replaces 4.7 million head weights with 35,218 and makes the model less sensitive to where a stroke is.
- The learning-rate schedule fine-tunes the last epochs.

Only the GAP head was also tested on its own (+0.83 validation points); the other changes were tested together (+2.45 more).

---

## Demo (notebook 06)

A Gradio page with a drawing canvas:
- Draw one Arabic letter and choose a model: **AHAWP (18 letters)** from notebook 04 or **Hijja (29 letters)** from notebook 05. Both are `Improved_CNN`, seed 42.
- The drawing goes through the same crop, pad, resize and invert steps as the AHAWP training images.
- The page shows the three most likely letters with their Arabic characters.

`demo.launch(share=True)` prints a temporary public link (valid for up to a week).

---



## References

1. N. Altwaijry, I. Al-Turaiki. Arabic handwriting recognition system using convolutional neural network. *Neural Computing and Applications* 33, 2249–2261 (2021). [doi:10.1007/s00521-020-05070-8](https://doi.org/10.1007/s00521-020-05070-8)
2. M. A. Khan. Arabic handwritten alphabets, words and paragraphs per user (AHAWP) dataset. *Data in Brief* 41, 107947 (2022).
3. Hijja dataset: [github.com/israksu/Hijja2](https://github.com/israksu/Hijja2)
4. A. Krizhevsky, I. Sutskever, G. E. Hinton. ImageNet classification with deep convolutional neural networks. NeurIPS 2012 (LRN settings).
5. N. Srivastava et al. Dropout: a simple way to prevent neural networks from overfitting. *JMLR* 15 (2014).
6. K. Simonyan, A. Zisserman. Very deep convolutional networks for large-scale image recognition. ICLR 2015 (stacked 3×3 convolutions).
7. S. Ioffe, C. Szegedy. Batch normalization. ICML 2015.
8. M. Lin, Q. Chen, S. Yan. Network in network. ICLR 2014 (global average pooling).
