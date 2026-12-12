# 🖼️ Semantic Segmentation of Person, Car, Chair & Clock

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1i7QRlExk8laU3mlafYWZsvJMbbFXWnRh?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![SegFormer](https://img.shields.io/badge/Model-SegFormer--B2-purple)
![License](https://img.shields.io/badge/License-MIT-green)

**Pixel-level semantic segmentation** of 4 object classes (person, car, chair, clock) plus background, on a 700-image mix of **ADE20K and COCO**.

I compared **CNN vs transformer architectures**, **loss functions for heavy class imbalance** and **data augmentation** (including rare-class copy-paste), then tested how well the best model generalises to **AI-generated images from Gemini**.

---

## 📌 Key results

| | |
|---|---|
| 🏆 **Best model** | **SegFormer-B2**, a vision transformer that clearly beat both CNNs |
| 🎯 **Best test mIoU** (4 object classes) | **0.648**: person 0.764 · car 0.779 · chair 0.413 · clock 0.636 |
| 🤖 **Gemini generalisation** | Found **28 of 36 objects (≈78%)** with **no false detections** |
| ⏰ **Hardest class** | Clock: only 0.14% of pixels, about **631× rarer** than background |

**Key findings**
- 🤖 **Transformers win.** SegFormer beat U-Net and DeepLabV3+, and the U-Net never learned the clock class at all (IoU 0.00).
- ⚖️ **Validation and test disagreed.** Weighted CE was best on validation (0.659), but plain CE was best on test (0.648). With only 8 clock images in the test set, a few images swing the score a lot.
- ✂️ **Copy-paste augmentation didn't help.** The pasted clocks lacked realistic context, and with only 32 unique clocks the model likely memorised them.
- 🚚 **Errors come from look-alike classes:** 94% of truck pixels were predicted as car, and 18% of table pixels as chair.
- 🔍 **Small objects** are the weak point for every model.

---

## 🗂️ Dataset

| | |
|---|---|
| **Images** | 700 (mixed ADE20K + COCO) |
| **Annotations** | 4,704 instances across 24 categories (4 are targets) |
| **Split** | 490 train / 105 val / 105 test, stratified by each image's rarest class |
| **Pixel share** | background 87.8% · person 9.2% · car 1.6% · chair 1.2% · clock 0.14% |

> The dataset isn't included here because the COCO and ADE20K images have their own licences.

---

## 🔬 Approach

**🛠️ Custom pre-processing tool.** Merges three annotation formats (COCO polygons, compressed RLE and crowd RLE) into 5-class semantic masks. It paints the **largest objects first**, so small objects like clocks aren't hidden behind bigger ones.

**🧪 Three experiments, each building on the previous winner:**

| Exp. | Question | Options compared | Winner (val mIoU) |
|:---:|---|---|---|
| 1 | Which architecture? | U-Net · DeepLabV3+ · SegFormer-B2 | **SegFormer-B2** (0.577) |
| 2 | Which loss for class imbalance? | CE · weighted CE · CE + Dice | **Weighted CE** (0.659) |
| 3 | Does augmentation help? | none · standard · standard + clock copy-paste | **Standard** (0.659) |

**📏 Baselines:** zero-shot DeepLabV3 (COCO/VOC) and SegFormer (ADE20K)

**🔎 Error analysis:** confusion matrices, accuracy by object size, look-alike classes and best/worst test images

**📐 Evaluation:** per-class IoU and **mIoU over the 4 object classes**. Background is 88% of pixels, so pixel accuracy would look good even when objects are missed.

<details>
<summary><b>Model and training details</b></summary>

| Model | Type | Params |
|---|---|---|
| U-Net + ResNet-34 | CNN encoder–decoder with skip connections | 24.4M |
| DeepLabV3+ + ResNet-34 | CNN with atrous convolutions | 22.4M |
| SegFormer-B2 | Hierarchical vision transformer | 27.4M |

All models were fine-tuned from ImageNet encoders using AdamW, a warm-up + cosine schedule and mixed precision, for 25 epochs at 384 × 384 input on a T4 GPU (about 5–9 minutes per run).

</details>

<details>
<summary><b>📊 Full test results (held-out test set, original resolution)</b></summary>

| Model | mIoU (objects) | Person | Car | Chair | Clock |
|---|:---:|:---:|:---:|:---:|:---:|
| U-Net (CE+Dice) | 0.374 | 0.685 | 0.601 | 0.210 | 0.000 |
| DeepLabV3+ (CE+Dice) | 0.515 | 0.674 | 0.654 | 0.190 | 0.541 |
| SegFormer-B2 (CE+Dice) | 0.590 | 0.752 | 0.713 | 0.368 | 0.526 |
| **SegFormer-B2 (CE)** | **0.648** | 0.764 | 0.779 | 0.413 | 0.636 |
| SegFormer-B2 (weighted CE), selected on val | 0.555 | 0.743 | 0.716 | 0.394 | 0.368 |
| SegFormer-B2 (wCE) + flip TTA | 0.556 | 0.742 | 0.717 | 0.401 | 0.366 |
| SegFormer-B2 (wCE), no augmentation | 0.531 | 0.738 | 0.721 | 0.324 | 0.338 |
| SegFormer-B2 (wCE) + copy-paste | 0.514 | 0.739 | 0.725 | 0.357 | 0.236 |
| Zero-shot DeepLabV3-R50 (COCO/VOC) | 0.511 | 0.848 | 0.782 | 0.413 | 0.000* |
| Zero-shot SegFormer-B2 (ADE20K) | 0.598 | 0.735 | 0.799 | 0.446 | 0.412 |

\* No clock class in COCO/VOC. The zero-shot baselines may be optimistic, because they were pre-trained on the datasets this one was drawn from.

Plots: `final_01_test_overview.png`, `final_02_confusion.png`, `final_03_size_analysis.png`, `final_05_qualitative.png` (in `Figures.zip`)

</details>

---

## 🤖 Generalisation to Gemini-generated images

I tested the best model on **10 Gemini-generated images**: realistic photos, a watercolour, an Impressionist painting, a pencil sketch, a cartoon, pixel art, a surreal melting clock and unusual poses (handstand, upside-down chair, top-down garage).

- ✅ Found **28 of 36 expected objects (≈78%)** with **no false detections**
- 👍 Strong on realistic photos and the Impressionist painting
- 👎 Struggled with the pencil sketch (missed the person and car) and small background cars
- 📉 Mean confidence dropped from **0.958** (real images) to **0.921** (Gemini), and was lowest on paintings, which suggests the model partly relies on **photographic texture**

Plots: `gemini_01_predictions.png`, `gemini_02_confidence_shift.png` (in `Figures.zip`)

---

## 🛠️ Tools

`Python` · `PyTorch` · `segmentation-models-pytorch` · `Hugging Face Transformers` · `pycocotools` · `NumPy` · `Matplotlib` · `Google Colab (T4 GPU)`

---

## ▶️ How to run

1. Click **Open in Colab** above, then **File → Save a copy in Drive**
2. Go to **Runtime → Change runtime type → T4 GPU**
3. Upload the dataset zip to Google Drive (the course dataset, or your own COCO-format data with the same 4 classes) and edit `ZIP_PATH` in the data-location cell
4. Go to **Runtime → Run all**. Training all runs takes **about 60–80 minutes**; finished runs are saved to Drive and skipped on re-run
5. To test your own images, upload them in **Section 9** of the notebook

**To run locally:** `pip install -r requirements.txt`, then open the downloaded `.ipynb` in Jupyter. The Google Drive paths will need small changes.

---

## 📁 Repository contents

| File | What it is |
|---|---|
| `Code` | Link to the full Colab notebook (EDA → pre-processing → training → evaluation → Gemini test) |
| `Figures.zip` | All plots from the notebook: EDA, training curves, test results, error analysis and Gemini predictions |
| `requirements.txt` | Packages needed to run outside Colab |
| `LICENSE` | MIT licence |

---

<details>
<summary><b>⚠️ Limitations & future work</b></summary>

- Small dataset (490 training images) and a single random seed per run. Repeating with several seeds would give confidence intervals.
- Very few clock examples in the test set, so clock IoU is noisy
- Square resizing distorts aspect ratio. Sliding-window inference could help small objects.
- Possible pre-training overlap with ADE20K/COCO for the zero-shot baselines
- **Next steps:** context-aware copy-paste, SAM-assisted labelling to collect more clock data, and higher-resolution training

</details>

<details>
<summary><b>📚 References</b></summary>

- Long, Shelhamer & Darrell (2015). *Fully Convolutional Networks for Semantic Segmentation.* CVPR.
- Ronneberger, Fischer & Brox (2015). *U-Net.* MICCAI.
- Chen et al. (2018). *Encoder-Decoder with Atrous Separable Convolution (DeepLabV3+).* ECCV.
- Xie et al. (2021). *SegFormer.* NeurIPS.
- Ghiasi et al. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method.* CVPR.
- Lin et al. (2014). *Microsoft COCO.* ECCV.
- Zhou et al. (2017). *Scene Parsing through ADE20K.* CVPR.

</details>

---

**Acknowledgements:** Built for the MSc module 7PAM2015 Research Methods in Data Science (University of Hertfordshire, 2026). Course material by Dr Pedro Carrilho and colleagues. Code was developed with the help of AI coding assistants, then run, tested and analysed by me.

👤 **Ram Sai Sayani**: MSc Data Science, University of Hertfordshire
[LinkedIn](https://www.linkedin.com/in/ramsaisayani) · [GitHub](https://github.com/Ram-sai7)
