# CV-FinalLab_Assessment
# Ulcer Detection Under Specular Reflections

Comparing three object detectors on ulcer images with tiny lesions, bright glare and overlapping ulcers: a sliding-window SVM, YOLO11s and RT-DETR-L.

**Amna Ali · FA23-BAI-060 · Computer Vision Final Lab Assessment**

## Detectors

| Stage | Detector | Approach |
|---|---|---|
| 1 | HOG + LBP + colour + SVM | Image pyramid, sliding window, NMS, one round of hard negative mining |
| 2 | YOLO11s | CNN with FPN/PAN neck, Mosaic and box-level Copy-Paste |
| 3 | RT-DETR-L | Transformer with object queries, no anchors, no NMS |

Stage 4 works out IoU, GIoU and NMS by hand and checks the result in code.

## Dataset

The notebook generates its own synthetic endoscopy-style dataset (320×320 px), so there is nothing to download.

| Split | Images | Ulcers | Tiny (< 32×32 px) | Images with overlapping ulcers |
|---|---|---|---|---|
| Train | 320 | 609 | 22.3 % | 108 |
| Validation | 70 | 131 | 27.5 % | 24 |
| Test | 70 | 136 | 30.9 % | 27 |

Each frame is also saved without its glare. A false positive that disappears in the glare-free copy is counted as caused by glare.

**Using real images:** set `USE_REAL_DATA = True` and point `REAL_DIR` to a YOLO-format folder:

```
my_ulcer_data/
├── images/{train,val,test}/
└── labels/{train,val,test}/    # class cx cy w h (normalised)
```

## How to run

1. Open `FA23-BAI-060_Amna_Ali_CV_Final_Lab.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all** (about one hour, mostly RT-DETR training).

The first cell installs `ultralytics`. The other libraries (OpenCV, scikit-learn, scikit-image, pandas, Matplotlib, PyTorch) are already in Colab.

## Results

All detectors are scored on the test set by the same COCO-style evaluator.

| Detector | mAP@0.50 | mAP@0.50:0.95 | AP small | AP large | FP / image | FPS |
|---|---|---|---|---|---|---|
| Classical SVM | 0.701 | 0.233 | 0.145 | 0.281 | 8.66 | 1.8 (CPU) |
| YOLO11s | pending | pending | pending | pending | pending | pending |
| RT-DETR-L | pending | pending | pending | pending | pending | pending |

### Effect of hard negative mining (SVM)

| | False positives | Caused by glare | Precision | Recall | mAP@0.50 |
|---|---|---|---|---|---|
| Before | 2126 | 367 | 0.053 | 0.868 | 0.412 |
| After | 606 | 114 | 0.158 | 0.838 | 0.701 |

## Limitations

- The images are synthetic, so these scores do not show how the detectors would perform on real patients.
- The test set is small (70 images).
- This is coursework and not a medical device.
