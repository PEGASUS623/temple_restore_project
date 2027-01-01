##  Live Link : https://templerestoreproject-web.vercel.app/

# temple_restore_project
AI-powered damage detection and virtual restoration preview for temple structures (mini project)
Mini project by a team of 3. Upload a photo of a damaged temple pillar to detect damage,
find matching references and preview a restoration for expert validation.

## Status
| Module | Folder | Status |
|---|---|---|
| Damage detection | `models/` | v1 ready |
| Matching and 3D assets | `matching/`, `assets_3d/` | In progress |
| Backend and dashboard | `app.py`, `index.html`, `database/` | In progress |

## Damage detection (v1)
- Model: YOLOv8s, trained in Google Colab
- Classes: crack, erosion, material_loss
- Data: MSD-Det and HeritageCracks (2567 annotated images)
- Validation mAP50: about 0.25
- Limitations: low accuracy, trained mostly on walls rather than temple pillars,
  and does not yet detect missing capitals or carvings

## Usage
    pip install ultralytics opencv-python
    python models/detect.py pillar.jpg

## Datasets
- MSD-Det: https://www.sciencedirect.com/science/article/abs/pii/S1296207425000780
- HeritageCracks: https://data.mendeley.com/datasets/b32hyvv2nn/3
