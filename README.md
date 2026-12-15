# Ship Detector

![Framework: Detectron2](https://img.shields.io/badge/Framework-Detectron2-FF6F00)
![Model: Faster R-CNN](https://img.shields.io/badge/Model-Faster_R--CNN-2E86C1)
![Platform: Google Colab](https://img.shields.io/badge/Platform-Google_Colab_GPU-F9AB00)
![Format: COCO](https://img.shields.io/badge/Dataset-COCO-4CAF50)

## Project Overview

This notebook presents a ship detection workflow built on Detectron2. It trains and evaluates a custom object detector to identify ships in images using bounding-box predictions, then visualizes detections over test images.

The notebook uses **Faster R-CNN with a ResNet-50 Feature Pyramid Network (FPN)**:

- Faster R-CNN provides a region-proposal-based two-stage object detection pipeline.
- ResNet-50 supplies the convolutional feature extractor.
- FPN combines features across spatial scales to support detection of objects at varying sizes.
- A Detectron2 pre-trained COCO checkpoint provides transfer-learning initialization.
- TensorBoard is used for monitoring training events.

The project is an executed notebook showcase trained in **Google Colab on a GPU**. It is intended for reviewing code, training logs, metrics, and visual results rather than for local execution.

## Dataset & Preprocessing

### Dataset source and format

| Item | Notebook detail |
|---|---|
| Dataset | Custom ship dataset, project `ships-jpq7v`, version 1 |
| Source | Roboflow |
| Annotation format | COCO |
| Training split | 3,208 images |
| Test/validation split | 150 images |
| Annotation files | `_annotations.coco.json` |
| Configured classes | 6 |

The notebook downloads the COCO dataset with Roboflow and registers separate Detectron2 datasets named `my_dataset_train` and `my_dataset_test`. The COCO annotation metadata is mapped to Detectron2 through `DatasetCatalog` and `MetadataCatalog`.

During registration, Detectron2 reported that category IDs in the annotations were outside the expected `[1, #categories]` range and applied automatic category mapping. Therefore, individual class names are not treated as confirmed project labels in this README.

### Preprocessing and data handling

- COCO annotations are loaded from JSON and associated with their corresponding image directories.
- Training annotations and bounding boxes are rendered on three randomly selected training images for visual verification.
- Dataset registration and metadata removal are repeated where needed to support reruns.
- At evaluation, Detectron2 applies `ResizeShortestEdge` with a shortest edge of 800 pixels and a maximum edge of 1333 pixels.
- No additional custom image augmentation operations are explicitly defined in the notebook.

## Model Architecture & Training Pipeline

### Architecture

| Component | Configuration |
|---|---|
| Task | Bounding-box object detection |
| Meta-architecture | Faster R-CNN |
| Backbone | ResNet-50 |
| Neck | Feature Pyramid Network (FPN) |
| Base configuration | `COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml` |
| Initialization | Detectron2 COCO Faster R-CNN checkpoint |
| Custom classes | 6 |

The model is initialized from the Detectron2 Model Zoo and fine-tuned on the registered ship dataset. The Detectron2 model summary records a `GeneralizedRCNN` with a five-level FPN stack and a ResNet bottom-up backbone.

### Training configuration

| Hyperparameter | Value |
|---|---|
| Images per batch | 2 |
| Base learning rate | 0.0025 |
| Maximum iterations | 3,000 |
| ROI batch size per image | 128 |
| Dataloader workers | 2 |
| Test score threshold | 0.5 |

### Training workflow

1. Configure a Detectron2 `CfgNode` from the Faster R-CNN ResNet-50 FPN Model Zoo baseline.
2. Register the ship dataset for training.
3. Initialize from pre-trained COCO checkpoint weights.
4. Build `DefaultTrainer`.
5. Resume or load existing training state when available.
6. Train for up to 3,000 iterations.
7. Save the resulting weights as `model_final.pth`.
8. Export the final model configuration to `config.yml`.

TensorBoard was launched against the Detectron2 `output` directory to monitor training events. The executed log reached iteration 2,999 with a final recorded total loss of **0.3365**.

| Final logged component | Value |
|---|---:|
| Total loss | 0.3365 |
| Classification loss | 0.1167 |
| Box regression loss | 0.2210 |
| RPN classification loss | 0.0005537 |
| RPN localization loss | 0.003553 |

## ONNX Export & Inference

The notebook does **not** contain an ONNX conversion or ONNX Runtime inference step. It does not export `model_final.pth` to `.onnx`, verify an ONNX graph, or run ONNX inference.

Its deployment-related artifacts are limited to:

- `model_final.pth`: trained Detectron2 model weights.
- `config.yml`: serialized Detectron2 model configuration.
- `./output/coco_instances_results.json`: COCO-format test predictions.

Inference in the notebook is performed directly with Detectron2's `DefaultPredictor`, using `model_final.pth` and a test score threshold of 0.5. The trained model receives test images and returns Detectron2 instance predictions containing labels, bounding boxes, and confidence scores.

## Evaluation & Results

### COCO bounding-box metrics

The notebook evaluates 150 test images with Detectron2's `COCOEvaluator` and reports the following bounding-box metrics:

| Metric | Score |
|---|---:|
| AP (`IoU=0.50:0.95`) | 22.537% |
| AP50 | 45.994% |
| AP75 | 16.146% |
| APl (large objects) | 22.568% |
| APs / APm | Not available (NaN) |
| AR, maxDets=1 | 25.9% |
| AR, maxDets=10 | 31.0% |
| AR, maxDets=100 | 31.0% |

The small- and medium-object COCO metrics are reported as `-1.000` or `NaN`, indicating that these categories could not be meaningfully computed from the recorded evaluation data.

The test evaluation completed in approximately 12 seconds. The recorded inference speed was about **0.080 seconds per batch per device**, with a pure compute time of approximately **0.079 seconds per batch**.

### Visual outcomes

- Three random training images were visualized with ground-truth bounding boxes and labels.
- The test set was rendered as detected-instance visualizations using `Visualizer.draw_instance_predictions`.
- Each test prediction overlay includes the detected ship label and confidence score subject to the 0.5 score threshold.
- Executed notebook outputs show 512 x 512 rendered test visualizations for the generated detections.

## Tech Stack

- **Framework:** Detectron2
- **Model:** Faster R-CNN
- **Backbone:** ResNet-50
- **Feature fusion:** Feature Pyramid Network (FPN)
- **Deep learning:** PyTorch
- **Dataset management:** Roboflow
- **Annotation format:** COCO JSON
- **Image processing:** OpenCV
- **Scientific/array utilities:** NumPy
- **Visualization:** Detectron2 Visualizer, OpenCV, TensorBoard
- **Notebook environment:** Google Colab GPU
- **Evaluation:** Detectron2 `COCOEvaluator`

## Viewing the Project

Open [`Ship_Detector_train.ipynb`](./Ship_Detector_train.ipynb) in Jupyter, Google Colab, or nbviewer to review the complete source, executed training logs, COCO metrics, TensorBoard integration, and rendered ship detections.
