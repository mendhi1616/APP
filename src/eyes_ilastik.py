import os
import subprocess
import numpy as np
import cv2
import tempfile
import uuid
import tifffile
from typing import Optional


DEFAULT_ILASTIK_BINARY = os.getenv("ILASTIK_PATH", "ilastik")
DEFAULT_ILASTIK_PROJECT = os.getenv("ILASTIK_PROJECT", "eyes.ilp")

def binarize_eye_prob(eye_prob: np.ndarray, debug_prefix: Optional[str] = None) -> np.ndarray:
    """Convertit la carte de prob en masque binaire (0/255)."""
    eye_prob = np.asarray(eye_prob)



    if eye_prob.ndim == 3:
        if eye_prob.shape[-1] >= 2:          
            eye_prob = eye_prob[..., 1]
        elif eye_prob.shape[0] >= 2:        
            eye_prob = eye_prob[1, ...]
        else:
            eye_prob = eye_prob.squeeze()


    if eye_prob.dtype == np.uint8:
        eye_prob_u8 = eye_prob
    elif np.issubdtype(eye_prob.dtype, np.floating):

        max_v = float(np.nanmax(eye_prob))
        if max_v <= 1.5:
            eye_prob_u8 = np.clip(eye_prob * 255.0, 0, 255).astype(np.uint8)
        else:
            min_v, max_v = float(np.nanmin(eye_prob)), float(np.nanmax(eye_prob))
            if max_v > min_v:
                eye_prob_u8 = ((eye_prob - min_v) * 255.0 / (max_v - min_v)).astype(np.uint8)
            else:
                eye_prob_u8 = np.zeros_like(eye_prob, dtype=np.uint8)
    elif eye_prob.dtype == np.uint16:
        eye_prob_u8 = (eye_prob / 257).astype(np.uint8)
    else:
        min_v, max_v = float(np.nanmin(eye_prob)), float(np.nanmax(eye_prob))
        if max_v > min_v:
            eye_prob_u8 = ((eye_prob - min_v) * 255.0 / (max_v - min_v)).astype(np.uint8)
        else:
            eye_prob_u8 = np.zeros_like(eye_prob, dtype=np.uint8)


    _, eye_mask = cv2.threshold(eye_prob_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eye_mask = cv2.morphologyEx(eye_mask, cv2.MORPH_OPEN, k, iterations=1)

    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_prob.png", eye_prob_u8)
        cv2.imwrite(f"{debug_prefix}_mask.png", eye_mask)

    return eye_mask


def run_ilastik_headless(
    image: np.ndarray,
    ilastik_binary_path: Optional[str] = None,
    ilastik_project_path: Optional[str] = None
) -> Optional[np.ndarray]:
    """Exécute Ilastik en mode headless et retourne la map de probabilités."""

    binary = ilastik_binary_path if ilastik_binary_path else DEFAULT_ILASTIK_BINARY
    project = ilastik_project_path if ilastik_project_path else DEFAULT_ILASTIK_PROJECT

    temp_dir = tempfile.gettempdir()
    input_path = os.path.join(temp_dir, f"ilastik_in_{uuid.uuid4()}.png")


    out_fmt = os.path.join(temp_dir, f"ilastik_out_{uuid.uuid4()}_{{nickname}}.tiff")


    ok = cv2.imwrite(input_path, image)
    if not ok or not os.path.exists(input_path):
        print(f"[Ilastik Error] Failed to write temp input: {input_path}")
        return None


    input_cli = input_path.replace("\\", "/")
    proj_cli = project.replace("\\", "/")
    out_cli = out_fmt.replace("\\", "/")

    cmd = [
        binary,
        "--headless",
        f"--project={proj_cli}",
        "--export_source=probabilities",
        "--output_format=tiff",
        f"--output_filename_format={out_cli}",
        input_cli,
    ]

    result = None
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if result.returncode != 0:
            print(f"[Ilastik Error] Code {result.returncode}")
            print("[Ilastik stdout]\n", (result.stdout or "")[-2000:])
            print("[Ilastik stderr]\n", (result.stderr or "")[-2000:])
            return None

    except Exception as e:
        print(f"[Ilastik Error] Exception: {e}")
        return None

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


    prefix = os.path.basename(out_fmt.split("{nickname}")[0])
    candidates = [f for f in os.listdir(temp_dir) if f.startswith(prefix) and f.lower().endswith(".tiff")]
    if not candidates:
        print(f"[Ilastik Error] Output file not created (pattern): {out_fmt}")
        if result is not None:
            print("[Ilastik stdout]\n", (result.stdout or "")[-2000:])
            print("[Ilastik stderr]\n", (result.stderr or "")[-2000:])
        return None

    output_path = os.path.join(temp_dir, candidates[0])

    try:
        prob_map = tifffile.imread(output_path)
    except Exception as e:
        print(f"[Ilastik Error] Could not read TIFF: {e}")
        return None
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)

    return prob_map


def detect_eyes_ilastik(
    image: np.ndarray,
    body_mask: np.ndarray,
    ilastik_binary_path: Optional[str] = None,
    ilastik_project_path: Optional[str] = None
) -> tuple:
    """Détecte les yeux via Ilastik."""
    
    prob_map = run_ilastik_headless(image, ilastik_binary_path, ilastik_project_path)

    if prob_map is None:
        return None, None, 0.0, "Ilastik failed"


    if prob_map.ndim == 3 and prob_map.shape[2] >= 2:
        c0 = prob_map[..., 0]
        c1 = prob_map[..., 1]
        

        if c1.max() == 0:

            eye_prob = c0
        else:

            eye_prob = c1
    else:
        eye_prob = prob_map


    img_h, img_w = image.shape[:2]
    if eye_prob.shape[:2] != (img_h, img_w):
        eye_prob = cv2.resize(eye_prob, (img_w, img_h), interpolation=cv2.INTER_LINEAR)


    if body_mask is not None:
        if body_mask.shape[:2] != (img_h, img_w):
            body_mask = cv2.resize(body_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        body_mask = cv2.dilate(body_mask, k, iterations=1)

        mask01 = (body_mask > 0).astype(np.float32)  # 0/1
        eye_prob = (eye_prob.astype(np.float32) * mask01)




    eye_mask = binarize_eye_prob(eye_prob)


    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(eye_mask, connectivity=8)


    components = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area > 10: 
            components.append((area, centroids[i]))


    components.sort(key=lambda x: x[0], reverse=True)

    if len(components) < 2:
        return None, None, 0.0, "Eyes not detected (<2 components)", eye_mask 


    c1 = components[0][1]
    c2 = components[1][1]

    eye_center_1 = (int(c1[0]), int(c1[1]))
    eye_center_2 = (int(c2[0]), int(c2[1]))


    dx = eye_center_1[0] - eye_center_2[0]
    dy = eye_center_1[1] - eye_center_2[1]
    distance_px = float(np.sqrt(dx * dx + dy * dy))

    return eye_center_1, eye_center_2, distance_px, "Success", eye_mask