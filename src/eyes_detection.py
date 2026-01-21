import cv2
import numpy as np
import math
import os
import sys
import argparse
from typing import Tuple, Optional, List, Dict, Any

from utils import read_image_with_unicode
from segmentation_body import segment_tadpole_sam2
from eyes_ilastik import detect_eyes_ilastik
from orientation import infer_orientation

def compute_en_from_eyes(mask_body: np.ndarray, eye1, eye2):
    eye_mid = (int((eye1[0] + eye2[0]) / 2), int((eye1[1] + eye2[1]) / 2))
    eye_mid_np = np.array(eye_mid, dtype=np.float32)

    eye_vec = np.array(eye2, dtype=np.float32) - np.array(eye1, dtype=np.float32)
    n = float(np.linalg.norm(eye_vec))
    if n <= 1e-6:
        return None, 0.0, eye_mid

    eye_vec /= n
    perp = np.array([-eye_vec[1], eye_vec[0]], dtype=np.float32)

    h, w = mask_body.shape[:2]
    max_step = int(np.hypot(h, w))

    def raycast(dir_vec):
        last_valid = None
        for step in range(1, max_step):
            x = int(eye_mid_np[0] + dir_vec[0] * step)
            y = int(eye_mid_np[1] + dir_vec[1] * step)
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            if mask_body[y, x] > 0:
                last_valid = (x, y)
            else:
                break
        if last_valid is None:
            return None, 0.0
        dist = float(np.linalg.norm(np.array(last_valid, dtype=np.float32) - eye_mid_np))
        return last_valid, dist

    p1, d1 = raycast(perp)
    p2, d2 = raycast(-perp)

    candidates = []
    if p1 is not None: candidates.append((p1, d1))
    if p2 is not None: candidates.append((p2, d2))

    if not candidates:
        return None, 0.0, eye_mid

    snout_point, snout_dist_px = min(candidates, key=lambda x: x[1])
    return snout_point, snout_dist_px, eye_mid


def analyze_tadpole_microscope(
    image_path: str,
    debug: bool = False,
    output_dir: Optional[str] = None,
    ilastik_binary_path: Optional[str] = None,
    ilastik_project_path: Optional[str] = None,
    eyes_only: bool = False,
    length_only: bool = False,   # <-- AJOUT
) -> Tuple[Optional[np.ndarray], float, float, float, str, str]:

    """
    Analyzes a tadpole image using SAM2 for body segmentation, Ilastik for eye detection,
    and a CNN for orientation classification.

    Returns: (annotated_image, body_length_px, eye_distance_px, snout_distance_px, status, orientation)
    """




    if not os.path.exists(image_path):
        return None, 0.0, 0.0, 0.0, "File not found", "unknown"

    img = read_image_with_unicode(image_path)
    if img is None:
        return None, 0.0, 0.0, 0.0, "Image unreadable", "unknown"

    output_img = img.copy()
    orientation, orientation_conf = "unknown", 0.0

    if debug:
        if output_dir is None:
            output_dir = "debug_output"
        os.makedirs(output_dir, exist_ok=True)




    mask_body = segment_tadpole_sam2(img, allow_border_touch=eyes_only)

    if debug and output_dir:
        cv2.imwrite(os.path.join(output_dir, "mask_body_sam2.png"), mask_body)


    if cv2.countNonZero(mask_body) == 0:
        return output_img, 0.0, 0.0, 0.0, "Body not detected (SAM2 failed)", "unknown"


    cnts, _ = cv2.findContours(mask_body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return output_img, 0.0, 0.0, 0.0, "No contours in mask", "unknown"

    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)

    cv2.drawContours(output_img, [hull], -1, (0, 255, 0), 2)





    x, y, w, h = cv2.boundingRect(mask_body)

    pad = int(0.1 * max(w, h))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img.shape[1], x + w + pad)
    y1 = min(img.shape[0], y + h + pad)

    cropped_body = img[y0:y1, x0:x1]




    pts = hull.reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    X = pts - mean


    cov = (X.T @ X) / max(len(X) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)


    principal = eigvecs[:, np.argmax(eigvals)].astype(np.float32)
    principal /= (np.linalg.norm(principal) + 1e-6)


    proj = X @ principal
    i_min = int(np.argmin(proj))
    i_max = int(np.argmax(proj))

    p_min = (mean + principal * proj[i_min]).astype(int)
    p_max = (mean + principal * proj[i_max]).astype(int)

    body_length_px = float(np.linalg.norm(p_max - p_min))


    cv2.arrowedLine(output_img, tuple(p_min), tuple(p_max), (0, 255, 255), 2, tipLength=0.03)
    cv2.putText(
        output_img,
        f"L={int(body_length_px)}",
        (min(p_min[0], p_max[0]), min(p_min[1], p_max[1]) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )


    H, W = img.shape[:2]
    img_diag = (H * H + W * W) ** 0.5

    MAX_BODY_LENGTH_PX = int(os.getenv("MAX_BODY_LENGTH_PX", "1400"))
    MAX_BODY_LENGTH_FRAC = float(os.getenv("MAX_BODY_LENGTH_FRAC", "0.85"))


    default_min_px = "180" if (not eyes_only) else "0"
    default_min_frac = "0.07" if (not eyes_only) else "0.00"

    MIN_BODY_LENGTH_PX = int(os.getenv("MIN_BODY_LENGTH_PX", default_min_px))
    MIN_BODY_LENGTH_FRAC = float(os.getenv("MIN_BODY_LENGTH_FRAC", default_min_frac))


    too_large = (body_length_px > MAX_BODY_LENGTH_FRAC * img_diag)
    if MAX_BODY_LENGTH_PX > 0:
        too_large = too_large or (body_length_px > MAX_BODY_LENGTH_PX)

    too_small = False

    if not eyes_only:
        too_small = (body_length_px < MIN_BODY_LENGTH_FRAC * img_diag)
        if MIN_BODY_LENGTH_PX > 0:
            too_small = too_small or (body_length_px < MIN_BODY_LENGTH_PX)

    if too_large:
        return output_img, 0.0, 0.0, 0.0, "Rejected: length too large (background)", orientation
    if too_small:
        return output_img, 0.0, 0.0, 0.0, "Rejected: length too small (artefact or tail missing)", orientation


    if length_only:
        orientation = "n/a"

        return output_img, body_length_px, 0.0, 0.0, "Success", orientation

    eye1 = None
    eye2 = None
    eye_dist_px = 0.0
    snout_dist_px = 0.0
    status_eyes = "Not computed"


    eye1, eye2, eye_dist_px, status_eyes, _ = detect_eyes_ilastik(
        img,
        mask_body,
        ilastik_binary_path=ilastik_binary_path,
        ilastik_project_path=ilastik_project_path,
    )


    zoom_used = "x1"
    px_per_mm_used = 167.0  

    if eyes_only and status_eyes == "Success" and eye_dist_px > 0:

        ZOOM2_EYES_PX_THRESHOLD = float(os.getenv("ZOOM2_EYES_PX_THRESHOLD", "150"))
        if eye_dist_px >= ZOOM2_EYES_PX_THRESHOLD:
            zoom_used = "x2"
            px_per_mm_used = 334.0
        else:
            zoom_used = "x1"
            px_per_mm_used = 167.0



    snout_point = None
    eye_mid = None
    snout_dist_px = 0.0


    if eye1 is not None and eye2 is not None and status_eyes == "Success":
        snout_point, snout_dist_px, eye_mid = compute_en_from_eyes(mask_body, eye1, eye2)
    if not eyes_only:
        MIN_EN_FRAC = 0.05
        min_en_px = MIN_EN_FRAC * body_length_px

        MIN_EYE_DIST_FRAC = 0.15
        min_eye_dist_px = MIN_EYE_DIST_FRAC * body_length_px

        MAX_EYE_DIST_FRAC = 0.50
        max_eye_dist_px = MAX_EYE_DIST_FRAC * body_length_px


        if eye1 is not None and eye2 is not None and status_eyes == "Success":

            eye_mid = (
                int((eye1[0] + eye2[0]) / 2),
                int((eye1[1] + eye2[1]) / 2),
            )
            eye_mid_np = np.array(eye_mid, dtype=np.float32)


            eye_vec = np.array(eye2, dtype=np.float32) - np.array(eye1, dtype=np.float32)
            n = float(np.linalg.norm(eye_vec))
            if n > 1e-6:
                eye_vec /= n
                perp = np.array([-eye_vec[1], eye_vec[0]], dtype=np.float32)

                h, w = mask_body.shape[:2]
                max_step = int(np.hypot(h, w))

                def raycast(dir_vec):
                    last_valid = None
                    for step in range(1, max_step):
                        x = int(eye_mid_np[0] + dir_vec[0] * step)
                        y = int(eye_mid_np[1] + dir_vec[1] * step)

                        if x < 0 or x >= w or y < 0 or y >= h:
                            break
                        if mask_body[y, x] > 0:
                            last_valid = (x, y)
                        else:
                            break

                    if last_valid is None:
                        return None, 0.0

                    dist = float(np.linalg.norm(np.array(last_valid, dtype=np.float32) - eye_mid_np))
                    return last_valid, dist

                p1, d1 = raycast(perp)
                p2, d2 = raycast(-perp)

                candidates = []
                if p1 is not None:
                    candidates.append((p1, d1))
                if p2 is not None:
                    candidates.append((p2, d2))

                if len(candidates) > 0:
                    snout_point, snout_dist_px = min(candidates, key=lambda x: x[1])


        if eye1 is not None and eye2 is not None and status_eyes == "Success":
            if snout_dist_px <= 0 or snout_dist_px < min_en_px:
                status_eyes = f"Rejected_EN_{snout_dist_px:.1f}px<{min_en_px:.1f}px"
                eye1 = None
                eye2 = None
                eye_dist_px = 0.0
                snout_dist_px = 0.0
                snout_point = None
                eye_mid = None


        if eye1 is not None and eye2 is not None and status_eyes == "Success":
            if eye_dist_px < min_eye_dist_px:
                status_eyes = f"Rejected_too_close_{eye_dist_px:.1f}px"
                eye1 = None
                eye2 = None
                eye_dist_px = 0.0
                snout_dist_px = 0.0
                snout_point = None
                eye_mid = None
            elif eye_dist_px > max_eye_dist_px:
                status_eyes = f"Rejected_too_far_{eye_dist_px:.1f}px"
                eye1 = None
                eye2 = None
                eye_dist_px = 0.0
                snout_dist_px = 0.0
                snout_point = None
                eye_mid = None


    if eyes_only:
        orientation, orientation_conf, ori_method = "n/a_top", 0.0, "top"
    else:
        orientation = "n/a"
        orientation_conf = 0.0
        ori_method = "disabled"


    if eye1 is not None and eye2 is not None and status_eyes == "Success" and eye_mid is not None:

        cv2.circle(output_img, eye1, 5, (255, 255, 0), -1)
        cv2.circle(output_img, eye2, 5, (255, 255, 0), -1)
        cv2.line(output_img, eye1, eye2, (255, 255, 255), 2)

        cv2.putText(
            output_img,
            f"D={int(eye_dist_px)}",
            (eye_mid[0], eye_mid[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )


        if snout_point is not None and snout_dist_px > 0:
            cv2.circle(output_img, snout_point, 5, (0, 0, 255), -1)
            cv2.line(output_img, eye_mid, snout_point, (255, 255, 255), 2)

            label_pos = (
                int((eye_mid[0] + snout_point[0]) / 2),
                int((eye_mid[1] + snout_point[1]) / 2) - 10,
            )
            cv2.putText(
                output_img,
                f"EN={int(snout_dist_px)}",
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )


    if eyes_only:
        zoom_used = "unknown"
        px_per_mm_used = None


        if isinstance(status_eyes, str) and status_eyes.startswith("Success") and eye_dist_px and eye_dist_px > 0:
            ZOOM2_EYES_PX_THRESHOLD = float(os.getenv("ZOOM2_EYES_PX_THRESHOLD", "150"))
            if eye_dist_px >= ZOOM2_EYES_PX_THRESHOLD:
                zoom_used = "x2"
                px_per_mm_used = 334
            else:
                zoom_used = "x1"
                px_per_mm_used = 167


        if px_per_mm_used is not None:
            status_eyes = f"{status_eyes}|zoom={zoom_used}|px_per_mm={px_per_mm_used}"
        else:
            status_eyes = f"{status_eyes}|zoom={zoom_used}"

    if debug and output_dir:
        cv2.imwrite(os.path.join(output_dir, "final_output.png"), output_img)

    return output_img, body_length_px, eye_dist_px, snout_dist_px, status_eyes, orientation



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test eyes detection on a single image.")
    parser.add_argument("image_path", nargs='?', help="Path to the input image")
    parser.add_argument("--ilastik-path", help="Path to Ilastik binary")
    parser.add_argument("--ilastik-project", help="Path to Ilastik project file")
    args = parser.parse_args()


    target_path = args.image_path
    if not target_path:

        print("No image path provided. Please provide a path as an argument.")
        sys.exit(1)

    print(f"Analyzing {target_path}...")

    annotated, length, eyes, snout, status, ori = analyze_tadpole_microscope(
        target_path,
        debug=True,
        output_dir="debug_test",
        ilastik_binary_path=args.ilastik_path,
        ilastik_project_path=args.ilastik_project
    )

    if annotated is not None:
        output_path = "test_result_segmentation.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\n✅ Result saved to: {os.path.abspath(output_path)}")
        print(f"Debug images saved to: {os.path.abspath('debug_test')}")
        print(f"📊 Metrics:")
        print(f"   - Body Length: {length} px")
        print(f"   - Eye Distance: {eyes} px")
        print(f"   - Orientation: {ori}")
        print(f"   - Status: {status}")
    else:
        print("❌ Analysis failed to produce an image.")
        print(f"   - Status: {status}")
