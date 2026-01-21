import os
import re
import sys
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from eyes_detection import analyze_tadpole_microscope
from eyes_ilastik import (
    run_ilastik_headless,
    binarize_eye_prob,
    DEFAULT_ILASTIK_BINARY,
    DEFAULT_ILASTIK_PROJECT,
)

try:

    from utils import read_image_with_unicode
except Exception:
    read_image_with_unicode = None

import cv2
import numpy as np


def get_image_files(input_path: str) -> List[str]:
    files = []
    SKIP_DIRS = {"annotated", "debug", "debug_fails", "fails", "output", "exports", "reports", "__pycache__"}

    for r, dirs, fns in os.walk(input_path):

        dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS]

        for fn in fns:
            if fn.lower().endswith((".jpg", ".jpeg", ".tif", ".tiff")):

                files.append(os.path.join(r, fn))


    files = sorted({str(Path(p).resolve()) for p in files})
    return files


import unicodedata
from pathlib import Path
import re
from typing import Tuple

def _norm_token(s: str) -> str:
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return s

def parse_path_metadata(path: str) -> Tuple[str, str, str]:
    """
    Déduit (stage, condition, replicat) à partir du chemin,
    en ignorant le dossier de vue (dessus/cote/dessous) s’il existe.

    Exemples :
    - .../results/fécondation II/EL/T3/cote/img.jpg
    - .../biométrie/fécondation II/EH/T1/dessus/img.jpg
    """
    p = Path(path)
    dirs = list(p.parts[:-1])  # sans le fichier


    for i, part in enumerate(dirs):
        if _norm_token(part) in ("biometrie",):
            dirs = dirs[i+1:]
            break

    def _is_view(tok: str) -> bool:
        t = _norm_token(tok)
        return t in {"dessus","top","overhead","cote","side","lateral","profil","profile","dessous","bottom","under","ventral"}

    def _is_replicat(tok: str) -> bool:
        return re.fullmatch(r"[Tt]\d+", tok) is not None

    stage = "Inconnu"
    condition = "Inc"
    replicat = "Inconnu"


    if dirs and _is_view(dirs[-1]):
        dirs = dirs[:-1]


    if dirs and _is_replicat(dirs[-1]):
        replicat = dirs[-1]
        dirs = dirs[:-1]


    if dirs:
        condition = dirs[-1]
        dirs = dirs[:-1]
    if dirs:
        stage = dirs[-1]

    return stage.strip(), condition.strip(), replicat.strip()



def categorize_status(body_length_px: float, status: str) -> str:
    s = (status or "").lower()
    if body_length_px <= 0 or "body not detected" in s or "sam2 failed" in s or "no contours" in s:
        return "Segmentation failed"
    if "ilastik failed" in s:
        return "Ilastik failed"
    if "rejected_too_close" in s:
        return "Rejected (eyes too close)"
    if "eyes not detected" in s or "<2 components" in s:
        return "Eyes <2 components"
    if "success" in s:
        return "Success"

    return status if status else "Unknown"


import unicodedata
from pathlib import Path

def determine_view(path: str, *args, **kwargs) -> str:
    """
    Déduit la vue UNIQUEMENT à partir du chemin (dossiers cote/dessus/dessous).
    """
    parts = [_norm_token(p) for p in Path(path).parts]
    if "dessus" in parts:
        return "dessus"
    if "dessous" in parts:
        return "dessous"
    if "cote" in parts:
        return "cote"
    return "inconnu"



def read_image_any(path: str) -> Optional[np.ndarray]:
    if read_image_with_unicode is not None:
        try:
            img = read_image_with_unicode(path)
            if img is not None:
                return img
        except Exception:
            pass

    return cv2.imread(path, cv2.IMREAD_COLOR)


def save_debug_on_fail(
    image_path: str,
    debug_root: str,
    idx: int,
    status: str,
    orientation: str,
    vue: str,
    ilastik_path: str,
    ilastik_project: str,
):
    """
    Save a debug bundle for a failing image:
    - original image copy
    - run analyze_tadpole_microscope(debug=True) to save mask + final overlay
    - ilastik probability + binarized mask (if possible)
    - meta.txt with details
    """
    stem = Path(image_path).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]+", "_", stem)[:80]
    out_dir = os.path.join(debug_root, f"{idx:05d}_{safe_stem}")
    os.makedirs(out_dir, exist_ok=True)


    try:
        shutil.copy2(image_path, os.path.join(out_dir, os.path.basename(image_path)))
    except Exception:
        pass


    try:
        analyze_tadpole_microscope(
            image_path,
            debug=True,
            output_dir=out_dir,
            ilastik_binary_path=ilastik_path,
            ilastik_project_path=ilastik_project,
        )
    except Exception:

        pass


    img = read_image_any(image_path)
    if img is not None:
        try:
            prob_map = run_ilastik_headless(img, ilastik_path, ilastik_project)
            if prob_map is not None:

                if prob_map.ndim == 3 and prob_map.shape[2] >= 2:
                    c0 = prob_map[..., 0]
                    c1 = prob_map[..., 1]
                    eye_prob = c0 if (np.max(c1) == 0) else c1
                else:
                    eye_prob = prob_map


                eye_prob_np = np.asarray(eye_prob)

                if eye_prob_np.dtype == np.uint8:
                    eye_prob_u8 = eye_prob_np
                else:
                    mn, mx = float(np.min(eye_prob_np)), float(np.max(eye_prob_np))
                    if mx > mn:
                        eye_prob_u8 = ((eye_prob_np - mn) * 255.0 / (mx - mn)).astype(np.uint8)
                    else:
                        eye_prob_u8 = np.zeros_like(eye_prob_np, dtype=np.uint8)

                cv2.imwrite(os.path.join(out_dir, "ilastik_eye_prob.png"), eye_prob_u8)


                debug_prefix = os.path.join(out_dir, "ilastik_eye")
                _ = binarize_eye_prob(eye_prob_np, debug_prefix=debug_prefix)
        except Exception:
            pass


    try:
        with open(os.path.join(out_dir, "meta.txt"), "w", encoding="utf-8") as f:
            f.write(f"file={image_path}\n")
            f.write(f"vue={vue}\n")
            f.write(f"orientation={orientation}\n")
            f.write(f"status={status}\n")
            f.write(f"ilastik_path={ilastik_path}\n")
            f.write(f"ilastik_project={ilastik_project}\n")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Batch analysis (clean) for Xenopus morphometry with debug-on-fail + zoom calibration.")
    parser.add_argument("input_dir", help="Root directory containing images")
    parser.add_argument("--output-csv", default="resultats_morpho.csv", help="Output CSV filename")
    parser.add_argument("--output-xlsx", default=None, help="Optional Excel output (.xlsx)")
    parser.add_argument("--annotated-dir", default=None, help="Optional folder to save annotated images")
    parser.add_argument("--max-images", type=int, default=None, help="Limit number of processed images (debug)")
    parser.add_argument("--every", type=int, default=1, help="Print 1 log line every N images (default=1)")


    parser.add_argument("--pixel-to-mm", type=float, default=(1.0/167.0), help="Calibration for overall/side view (mm per pixel). Reference : 1mm = 167px.")
    parser.add_argument("--facteur-queue", type=float, default=1.0, help="Total length estimate factor from body length")
    parser.add_argument("--zoom-top", type=float, default=2.0, help="Zoom factor for top view images (x2 by default)")


    parser.add_argument("--ilastik-path", default=DEFAULT_ILASTIK_BINARY, help="Path to ilastik.exe")
    parser.add_argument("--ilastik-project", default=DEFAULT_ILASTIK_PROJECT, help="Path to eyes.ilp")


    parser.add_argument("--top-keywords", default="yeux,intestin,zoom,x2,dessus,top",
                        help="Comma-separated keywords to identify top-view images from path/name")


    parser.add_argument("--debug-fails-dir", default="debug_fails", help="Folder where failing cases are saved")
    parser.add_argument("--no-debug-on-fail", action="store_true", help="Disable saving debug bundles on failures")

    args = parser.parse_args()

    input_dir = args.input_dir
    if not os.path.exists(input_dir):
        print(f"❌ Input folder not found: {input_dir}")
        sys.exit(1)

    files = get_image_files(input_dir)
    files = sorted(set(files))  
    files.sort()
    if args.max_images is not None:
        files = files[: args.max_images]

    if not files:
        print("❌ No images found.")
        sys.exit(1)

    if args.annotated_dir:
        os.makedirs(args.annotated_dir, exist_ok=True)

    top_keywords = [k.strip().lower() for k in args.top_keywords.split(",") if k.strip()]

    debug_on_fail = not args.no_debug_on_fail
    if debug_on_fail:
        os.makedirs(args.debug_fails_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []


    total = 0
    ok_length = 0
    ok_eyes = 0
    top_count = 0
    top_ok_eyes = 0

    status_counter: Dict[str, int] = {}

    for i, path in enumerate(files, start=1):
        total += 1
        name = os.path.basename(path)


        vue = determine_view(path, None, None, 0.0, top_keywords)
        if vue == "dessous":
            continue
        if vue == "dessus":
            top_count += 1

        try:

            if vue == "dessus":

                annotated, len_px, eyes_px, snout_px, status, orientation = analyze_tadpole_microscope(
                    path,
                    debug=False,
                    ilastik_binary_path=args.ilastik_path,
                    ilastik_project_path=args.ilastik_project,
                    eyes_only=True,
                    length_only=False,   
                )
            else:

                annotated, len_px, eyes_px, snout_px, status, orientation = analyze_tadpole_microscope(
                    path,
                    debug=False,
                    ilastik_binary_path=args.ilastik_path,
                    ilastik_project_path=args.ilastik_project,
                    eyes_only=False,
                    length_only=True, 
                )
        except Exception as e:
            annotated, len_px, eyes_px, snout_px, status, orientation = None, 0.0, 0.0, 0.0, f"Crash: {e}", "error"


        px_to_mm = args.pixel_to_mm / args.zoom_top if vue == "dessus" else args.pixel_to_mm

        import numpy as np

        if vue == "dessus":
            corps_mm = np.nan
            total_mm = np.nan
            eyes_mm = float(eyes_px) * px_to_mm if (eyes_px and eyes_px > 0) else np.nan
            snout_mm = float(snout_px) * px_to_mm if (snout_px and snout_px > 0) else np.nan
            ratio = np.nan
            ratio_en = np.nan
        else:
            corps_mm = float(len_px) * px_to_mm if (len_px and len_px > 0) else np.nan
            total_mm = (corps_mm * args.facteur_queue) if (corps_mm == corps_mm) else np.nan
            eyes_mm = np.nan
            snout_mm = np.nan
            ratio = np.nan
            ratio_en = np.nan

        if len_px > 0:
            ok_length += 1
        if status == "Success" and eyes_px > 0:
            ok_eyes += 1
            if vue == "dessus":
                top_ok_eyes += 1

        cat = categorize_status(len_px, status)
        status_counter[cat] = status_counter.get(cat, 0) + 1

        stage, cond, rep = parse_path_metadata(path)

        rows.append({
            "Fécondation": stage,
            "Condition": cond,
            "Réplicat": rep,
            "Fichier": name,
            "Vue": vue,
            "Pixel_to_mm_utilisé": px_to_mm,
            "Corps_mm": round(corps_mm, 3) if corps_mm == corps_mm else np.nan,
            "Total_Estimé_mm": round(float(total_mm), 3) if total_mm == total_mm else np.nan,
            "Dist_Yeux_mm": round(float(eyes_mm), 3) if eyes_mm == eyes_mm else np.nan,
            "Dist_Nez_mm": round(float(snout_mm), 3) if snout_mm == snout_mm else np.nan,
            "Rapport": ratio,
            "Rapport_EN": ratio_en,
            "Statut": status,
            "Catégorie": cat,
            "Orientation": "n/a",
            "Chemin_Complet": path,
        })

        if args.annotated_dir and annotated is not None:
            out_img_path = os.path.join(args.annotated_dir, f"{i:05d}_{Path(name).stem}.png")
            try:
                cv2.imwrite(out_img_path, annotated)
            except Exception:
                pass

        should_debug = False
        if cat == "Segmentation failed":
            should_debug = True
        elif vue == "dessus" and status != "Success":
            should_debug = True

        if debug_on_fail and should_debug:
            save_debug_on_fail(
                image_path=path,
                debug_root=args.debug_fails_dir,
                idx=i,
                status=status,
                orientation=orientation,
                vue=vue,
                ilastik_path=args.ilastik_path,
                ilastik_project=args.ilastik_project,
                
            )

        if args.every <= 1 or (i % args.every == 0) or (i == len(files)):
            print(f"[{i}/{len(files)}] {name} | vue={vue} | Lpx={int(len_px)} | eyes={int(eyes_px)} | status={status}")


    df = pd.DataFrame(rows)

    df.to_csv(args.output_csv, index=False, sep=";", encoding="utf-8-sig")


    if args.output_xlsx:
        df.to_excel(args.output_xlsx, index=False)


    print("\n" + "=" * 60)
    print("📊 RÉSUMÉ BATCH")
    print(f"Images total : {total}")
    print(f"Longueur OK  : {ok_length} ({(ok_length/total*100):.1f}%)")
    print(f"Yeux OK      : {ok_eyes} ({(ok_eyes/total*100):.1f}%)")
    if top_count > 0:
        print(f"Dessus (détecté) : {top_count}")
        print(f"Yeux OK (dessus) : {top_ok_eyes} ({(top_ok_eyes/top_count*100):.1f}%)")
    print("\nRépartition par catégorie :")
    for k, v in sorted(status_counter.items(), key=lambda x: (-x[1], x[0])):
        print(f" - {k}: {v}")
    print("=" * 60)
    print(f"✅ CSV: {os.path.abspath(args.output_csv)}")
    if args.output_xlsx:
        print(f"✅ XLSX: {os.path.abspath(args.output_xlsx)}")
    if args.annotated_dir:
        print(f"🖼️ Annotated: {os.path.abspath(args.annotated_dir)}")
    if debug_on_fail:
        print(f"🧰 Debug fails: {os.path.abspath(args.debug_fails_dir)}")


if __name__ == "__main__":
    main()
