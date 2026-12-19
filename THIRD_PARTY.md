# Third-party components and licences

Each licence below was read from the official source named in the last column on 2026-12-20. "Not verified" means the
official statement could not be retrieved and is not claimed.

| Component | Use here | Licence | Source checked |
|---|---|---|---|
| ultralytics (YOLO-World `yolov8s-worldv2`, `yolov8m-worldv2` loading and export) | detector, ONNX export, CLIP text features | AGPL-3.0 | GitHub licence of ultralytics/ultralytics |
| ultralytics/CLIP fork | text encoder for YOLO-World prompts | AGPL-3.0 | GitHub licence of ultralytics/CLIP |
| YOLO-World original code (AILab-CVC) | reference for the architecture; not imported | GPL-3.0 | GitHub licence of AILab-CVC/YOLO-World |
| YOLO-World weights as distributed by ultralytics | fetched by ultralytics at run time, not in this repo | not verified separately (distributed by ultralytics; treat as AGPL-3.0 like the ultralytics repo) | none |
| OWLv2 (`google/owlv2-base-patch16-ensemble`, `google/owlv2-base-patch16`) via transformers | second detector | Apache-2.0 (model cards) | Hugging Face model metadata |
| transformers | loads OWLv2 | Apache-2.0 | GitHub licence of huggingface/transformers |
| TensorFlow | TFLite conversion | Apache-2.0 | GitHub licence of tensorflow/tensorflow |
| LiteRT (`ai-edge-litert`) | TFLite inference | Apache-2.0 | GitHub licence of google-ai-edge/LiteRT |
| onnx2tf | ONNX to TFLite conversion | MIT | GitHub licence of PINTO0309/onnx2tf |
| openai/CLIP | not imported; listed because the ultralytics fork derives from it | MIT | GitHub licence of openai/CLIP |
| RF-DETR | not used by any script in this repo | Apache-2.0 | GitHub licence of roboflow/rf-detr |
| LVIS annotations and API | ground truth and AP computation (fetched, not included) | not verified (the lvis-api repository declares no licence on GitHub) | none |
| COCO images (calibration, LVIS images) | fetched at run time, not included | not verified | none |
| Open Images V7 | second dataset (fetched, not included) | annotations CC BY 4.0; images listed as CC BY 2.0, with no warranty per the dataset page | Open Images V7 description page |
| Google `benchmark_model` (TFLite tool) | phone runs, fetched by `get_benchmark_model.sh` | not verified | none |

This repository is AGPL-3.0-or-later (see LICENSE) because it imports ultralytics. The stored result summaries under
`results/` are derived from the datasets above; no images, annotations or model weights are included.
