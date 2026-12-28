# PlantDoc · Detecting leaf diseases in photographs

Can changing leaf colors during training hurt detection when discoloration is a symptom? This project compares a COCO-pretrained YOLOv8n baseline with a second run that disables hue, saturation and brightness augmentation. The detector predicts leaf bounding boxes and the dataset's crop or disease labels. It does not segment individual lesions.

**Status** — The raw annotations have been audited. Training and test scores are pending. The notebook has no precomputed predictions.

## Run on a GPU

Open [PlantDoc.ipynb](PlantDoc.ipynb) from this directory on a GPU machine, or use the commands below. Use Python 3.11 in a fresh environment with PyTorch 2.6.0 and torchvision 0.21.0 built for your hardware. Internet access is needed for the initial archive and pretrained weights. Use a persistent working directory and keep it at the same path after preparation.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python prepare.py
python run.py train --name baseline --device 0
python run.py train --name no_color --no-color --device 0
```

For a CPU integration check use `python run.py smoke --device cpu` after preparation. This trains for one epoch on 2% of the training images at 320 pixels. It cannot establish detector performance. If GPU memory is limited, lower `--batch` equally for both experiments. Training defaults to 50 epochs, patience 10, batch 8, 640 pixels and seed 42. A single seed gives a preliminary comparison.

Inspect `data/audit.json` for exclusions, `data/manifest.csv` for split assignments and `runs/<name>/results.csv` for validation curves. Compare peak validation mAP50–95, then test only the selected run. The example assumes baseline wins. Substitute no_color if appropriate.

```bash
python run.py test --name baseline --device 0
python run.py predict --name baseline --source leaf.jpg --conf 0.25
```

Use a real image path in place of leaf.jpg. Predictions include annotated images and normalized labels with confidence under runs/. Test metrics go to `runs/<name>-test/metrics.json`. Inspect the confusion matrix and examples of missed small leaves alongside aggregate precision, recall and average precision. AP50 uses IoU 0.50. mAP50–95 averages over ten thresholds in steps of 0.05 and classes with ground truth. Prediction confidence does not set the evaluation threshold.

## What the annotations show

| Raw CSV | Unique filenames | Boxes | Labels | Median box area / image area |
|---|---:|---:|---:|---:|
| Train | 2,345 | 8,469 | 29 | 6.50% |
| Test | 236 | 452 | 27 | 17.58% |

These are CSV counts before filtering. The [class table](class_counts.csv) shows 827 blueberry boxes but just two tomato spider-mite boxes. Potato leaf and tomato spider mites have zero test examples. Their test AP cannot be estimated. The larger median test box may also affect performance.

Of 16 shared filenames, 11 have identical Git blob hashes. Preparation gives test images priority and removes repeated decoded RGB images across and within splits, keeping the first copy. Review exclusions for conflicting annotations. Near duplicates can remain. A seeded 15% validation sample comes from the remaining training images, retaining training coverage for every class. Test images never participate in training or early stopping.

The converter assumes one-based inclusive coordinates, clips boxes and repairs four zero-size records using decoded dimensions. It normalizes other boxes by the annotated dimensions and logs mismatches. It reads ZIP entries directly to support Windows filenames and saves RGB JPEG copies with hashed names. For an offline run, supply the pinned GitHub source ZIP as plantdoc.zip. To reproduce the raw audit, place train_labels.csv and test_labels.csv beside that ZIP and run `python audit.py`.

## Sources

- Singh et al., [PlantDoc: A Dataset for Visual Plant Disease Detection](https://arxiv.org/abs/1911.10317), 2020. The paper uses a different experimental setup. Its numbers are not results of this project.
- [Official detection dataset](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/tree/4730a233a555b30ee98e0879c63ad25d82407455), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived counts, split filtering and coordinate conversions are documented above.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/tree/v8.3.161). Review its license before redistribution.

This is a research prototype. Field performance requires independent evaluation across farms, lighting conditions and cultivars.
