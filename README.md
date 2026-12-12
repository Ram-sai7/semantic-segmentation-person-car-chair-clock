# Semantic Segmentation of Person, Car, Chair and Clock

[![Open In Colab]: https://colab.research.google.com/drive/1i7QRlExk8laU3mlafYWZsvJMbbFXWnRh?usp=sharing

Pixel-level semantic segmentation of **4 object classes (person, car, chair, clock) + background** on a 700-image mix of **ADE20K** and **COCO**. The project compares CNN and transformer architectures, loss functions for class imbalance, and data augmentation (including rare-class copy-paste). It also tests how well the best model generalises to **AI-generated images from Gemini**.

> Built for the MSc module *7PAM2015 Research Methods in Data Science* (University of Hertfordshire, 2026).

---

## Repository contents
| File | What it is |
|---|---|
| [`Code`](Code) | Link to the full Google Colab notebook (EDA → pre-processing → training → evaluation → Gemini test) |
| [`Figures.zip`](Figures.zip) | All plots produced by the notebook (EDA, experiment curves, test results, error analysis, Gemini predictions) |
| [`requirements.txt`](requirements.txt) | Python packages needed to run the notebook outside Colab |
| [`LICENSE`](LICENSE) | Licence for this repository |

## Highlights
- **Pre-processing tool** that merges three annotation formats (COCO polygons, compressed RLE, crowd RLE) into 5-class semantic masks. It paints the largest objects first, so small objects such as clocks are not hidden by bigger ones behind them.
- **Three experiments**: architecture → loss function → data augmentation. Each one builds on the winner of the previous one.
- **Two zero-shot baselines**: DeepLabV3 (COCO/VOC) and SegFormer (ADE20K).
- **Error analysis**: confusion matrices, accuracy by object size, look-alike classes (e.g. truck → car), and best/worst test images.
- **Generalisation test**: 10 Gemini-generated images, including paintings, sketches, cartoons and unusual poses.

## Dataset
| | |
|---|---|
| Images | 700 (mixed ADE20K + COCO) |
| Annotations | 4,704 instances, 24 categories (4 are targets) |
| Split | 490 train / 105 val / 105 test, stratified by the rarest class in each image |
| Pixel share | background 87.8% · person 9.2% · car 1.6% · chair 1.2% · **clock 0.14%** |

Clock is the hardest class: it appears in only 48 images and is about **631× rarer than background** at pixel level.
The dataset is **not included** in this repo because the images come from [COCO](https://cocodataset.org) and [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/), which have their own licences.

## Models
| Model | Type | Params |
|---|---|---|
| U-Net + ResNet-34 | CNN encoder–decoder with skip connections | 24.4 M |
| DeepLabV3+ + ResNet-34 | CNN with atrous convolutions | 22.4 M |
| SegFormer-B2 | Hierarchical vision transformer | 27.4 M |

All three were **fine-tuned by me** from ImageNet encoders: AdamW, warm-up + cosine schedule, mixed precision, 25 epochs, 384 × 384 input, T4 GPU, about 5–9 minutes per run.
Evaluation uses **IoU per class** and **mIoU over the 4 object classes**, because background is 88% of pixels and makes pixel accuracy look good even when objects are missed.

## Experiments
| Exp. | Question | Options compared | Winner (validation) |
|---|---|---|---|
| 1 | Which architecture? | U-Net · DeepLabV3+ · SegFormer-B2 | **SegFormer-B2** (0.577) |
| 2 | Which loss for the imbalance? | CE · weighted CE · CE + Dice | **Weighted CE** (0.659) |
| 3 | Does data augmentation help? | none · standard · standard + clock copy-paste | **Standard** (0.659) |

## Results (held-out test set, original resolution)
| Model | test mIoU (objects) | person | car | chair | clock |
|---|---|---|---|---|---|
| U-Net (CE+Dice) | 0.374 | 0.685 | 0.601 | 0.210 | 0.000 |
| DeepLabV3+ (CE+Dice) | 0.515 | 0.674 | 0.654 | 0.190 | 0.541 |
| SegFormer-B2 (CE+Dice) | 0.590 | 0.752 | 0.713 | 0.368 | 0.526 |
| **SegFormer-B2 (CE)** | **0.648** | 0.764 | 0.779 | 0.413 | **0.636** |
| SegFormer-B2 (weighted CE) – *selected on val* | 0.555 | 0.743 | 0.716 | 0.394 | 0.368 |
| SegFormer-B2 (wCE) + flip TTA | 0.556 | 0.742 | 0.717 | 0.401 | 0.366 |
| SegFormer-B2 (wCE), no augmentation | 0.531 | 0.738 | 0.721 | 0.324 | 0.338 |
| SegFormer-B2 (wCE) + copy-paste | 0.514 | 0.739 | 0.725 | 0.357 | 0.236 |
| *Zero-shot DeepLabV3-R50 (COCO/VOC)* | 0.511 | 0.848 | 0.782 | 0.413 | 0.000 (no clock class) |
| *Zero-shot SegFormer-B2 (ADE20K)* | 0.598 | 0.735 | 0.799 | 0.446 | 0.412 |

📊 The plots behind these numbers are in [`Figures.zip`](Figures.zip): `final_01_test_overview.png`, `final_02_confusion.png`, `final_03_size_analysis.png` and `final_05_qualitative.png`.

### Key findings
- **The transformer won clearly.** SegFormer beat both CNNs. The U-Net never learned the clock class at all (IoU 0.00).
- **The validation and test sets disagreed.** Weighted CE was best on validation (0.659), but plain CE was best on test (0.648). The test set has only 8 clock images, so a few images swing the clock IoU, and therefore the mean, a lot.
- **Copy-paste did not help.** Pasted clocks have no realistic context (lighting, wall, scale), and the bank had only 32 unique clocks, so the model probably memorised them.
- **Look-alike classes cause the errors.** 94% of truck pixels were predicted as *car*, and 18% of table pixels as *chair*. These are reasonable mistakes, because trucks and tables count as background in this task.
- **Small objects are the weak point** for every model.
- The zero-shot baselines are strong but may be **optimistic**: they were pre-trained on the same datasets this one was drawn from.

## Generalisation to Gemini images
Ten images were generated with Gemini: realistic photos, a watercolour, an Impressionist painting, a pencil sketch, a cartoon, pixel art, a surreal melting clock, and unusual poses (handstand, upside-down chair, top-down garage).

- The best model found **28 of the 36 expected objects (≈78%)** with no false detections.
- It did well on realistic photos and the Impressionist painting. It struggled with the **pencil sketch** (missed person and car) and **small background cars**.
- Mean confidence fell from **0.958 on real test images to 0.921 on Gemini images**. The lowest was on paintings, which suggests the model relies partly on photographic texture.

📊 See `gemini_01_predictions.png` and `gemini_02_confidence_shift.png` in [`Figures.zip`](Figures.zip).

## How to run
1. Open the notebook from the **Open in Colab** badge above (or the link in [`Code`](Code)), then *File → Save a copy in Drive*.
2. Select *Runtime → Change runtime type → T4 GPU*.
3. Upload the dataset zip to Google Drive (the course dataset, or your own COCO-format data with the same 4 classes) and edit `ZIP_PATH` in the data-location cell.
4. *Runtime → Run all*. Training all runs takes about 60–80 minutes. Finished runs are saved to Drive and skipped on re-run.
5. To test your own images, upload them in Section 9 of the notebook.

To run locally instead: `pip install -r requirements.txt`, then open the downloaded `.ipynb` in Jupyter. The Google Drive cells will need small path changes.

## Limitations and future work
- Small dataset (490 training images) and a single random seed per run. Repeating with several seeds would give confidence intervals.
- Very few clock examples in the test set, so clock IoU is noisy.
- Square resizing distorts aspect ratio. Sliding-window inference could help small objects.
- Possible pre-training overlap with ADE20K/COCO for the zero-shot baselines.
- Next steps: more realistic copy-paste (context-aware placement), SAM-assisted labelling to get more clock data, and higher-resolution training.

## References
- Long, Shelhamer & Darrell (2015). *Fully Convolutional Networks for Semantic Segmentation.* CVPR.
- Ronneberger, Fischer & Brox (2015). *U-Net.* MICCAI.
- Chen et al. (2018). *Encoder-Decoder with Atrous Separable Convolution (DeepLabV3+).* ECCV.
- Xie et al. (2021). *SegFormer.* NeurIPS.
- Ghiasi et al. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method.* CVPR.
- Lin et al. (2014). *Microsoft COCO.* ECCV · Zhou et al. (2017). *Scene Parsing through ADE20K.* CVPR.

## Acknowledgements
Course material by Dr Pedro Carrilho and colleagues. Code was developed with the help of AI coding assistants, then run, tested and analysed by me.

Author
Ram Sai Sayani
