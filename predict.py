import numpy as np
import torch
import torchxrayvision as xrv

print("[INFO] Loading pretrained model...")
_model = xrv.models.DenseNet(weights="densenet121-res224-all")
_model.eval()
print("[INFO] Model ready.")

DISEASE_CLASSES = [
    "Normal",
    "Pneumonia Bacterial",
    "Pneumonia Viral",
    "Tuberculosis",
]
def run_prediction(tensor: np.ndarray) -> dict:
    img = tensor[0, :, :, 0]
    img = img * 2048 - 1024
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()

    with torch.no_grad():
        preds = _model(img_tensor)[0]

    scores        = dict(zip(_model.pathologies, preds.numpy()))
    pneumonia     = float(scores.get("Pneumonia",     0))
    consolidation = float(scores.get("Consolidation", 0))
    infiltration  = float(scores.get("Infiltration",  0))
    tb            = float(scores.get("Tuberculosis",  0))

    print(f"[DEBUG] pneumonia={pneumonia:.3f}  consolidation={consolidation:.3f}  infiltration={infiltration:.3f}  tb={tb:.3f}")

    if tb > 0.15:
        disease    = "Tuberculosis"
        confidence = round(tb * 100 * 2.5, 1)
    elif pneumonia > 0.15 or consolidation > 0.15 or infiltration > 0.20:
        score      = max(pneumonia, consolidation, infiltration)
        disease    = "Pneumonia Bacterial" if consolidation > infiltration else "Pneumonia Viral"
        confidence = round(min(score * 100 * 2.5, 98.0), 1)
    else:
        disease    = "Normal"
        confidence = round((1 - max(pneumonia, tb)) * 100, 1)

    return {
        "disease":    disease,
        "confidence": confidence,
        "all_scores": list(preds.numpy()),
    }