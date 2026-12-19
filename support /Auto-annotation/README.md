# Automatic annotation notebooks (Google Colab) — Anika Afrin Toma

| Notebook | Detector + tracker | Use |
|---|---|---|
| `Auto_Annotate_Videos_Colab.ipynb` | YOLO11s + MOG2 + BoT-SORT + clean-up | **the one we use** (best on our ground truth) |
| `Auto_Annotate_Videos_Colab_YOLOE_ByteTrack.ipynb` | YOLOE (text prompts) + ByteTrack | alternative we tested; scored lower on all 5 ground-truth videos |

## How to use
1. Open the notebook in Google Colab, *Runtime → Change runtime type → T4 GPU*.
2. Upload a zip of your videos (CVAT files optional: if present, the notebook also scores itself against them).
3. Run all cells. For every video you get CVAT files (`annotations.xml`, MOT `_gt.txt`), a preview video with the boxes, an object list and a summary.
4. Import into CVAT, check and fix, export.

Speed on a Colab T4: about 10–26 frames per second (1080p to 768×432). Results are in `New_Datasets/Auto_Annotated_videos/`.
