import os
import sys
import numpy as np
import cv2
import torch

try:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    HAS_SAM2 = True
except ImportError:
    HAS_SAM2 = False

SAM2_PREDICTOR = None

BODY_MIN_AREA_RATIO = float(os.getenv("BODY_MIN_AREA_RATIO", "0.004"))     
BODY_MAX_AREA_RATIO = float(os.getenv("BODY_MAX_AREA_RATIO", "0.2"))      
BODY_MAX_AREA_RATIO_TOP = float(os.getenv("BODY_MAX_AREA_RATIO_TOP", "0.55")) 


BODY_MIN_BBOX_RATIO = float(os.getenv("BODY_MIN_BBOX_RATIO", "0.06"))    
BODY_MIN_DARK_FRAC = float(os.getenv("BODY_MIN_DARK_FRAC", "0.02"))        

import cv2
import numpy as np

def preseg_by_border_color(image_bgr: np.ndarray, glare_u8: np.ndarray, border: int = 20) -> np.ndarray:
    """Fallback générique: détecte le fond via les bordures, segmente le têtard par distance couleur."""
    H, W = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


    m = np.zeros((H, W), np.uint8)
    m[:border, :] = 255
    m[-border:, :] = 255
    m[:, :border] = 255
    m[:, -border:] = 255


    if glare_u8 is not None:
        m[glare_u8 > 0] = 0

    ys, xs = np.where(m > 0)
    if len(xs) < 100:
        return np.zeros((H, W), np.uint8)

    bg = np.median(lab[ys, xs, :], axis=0)  # couleur fond estimée (L,a,b)


    d = np.sqrt(((lab - bg) ** 2).sum(axis=2)).astype(np.float32)
    d_u8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


    _, fg = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    if glare_u8 is not None:
        fg[glare_u8 > 0] = 0


    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=3)

    return fg


def _mask_area_ratio(mask_u8: np.ndarray) -> float:
    """Return mask area / image area for a uint8 mask (0/255)."""
    h, w = mask_u8.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    return float(cv2.countNonZero(mask_u8)) / float(h * w)

def _is_mask_size_valid(mask_u8: np.ndarray, allow_border_touch: bool = False) -> bool:
    """Check if mask area is within configured min/max ratios (max différent en vue dessus)."""
    r = _mask_area_ratio(mask_u8)
    max_r = BODY_MAX_AREA_RATIO_TOP if allow_border_touch else BODY_MAX_AREA_RATIO
    return (r >= BODY_MIN_AREA_RATIO) and (r <= max_r)



def initialize_sam2():
    global SAM2_PREDICTOR
    if SAM2_PREDICTOR is not None: return SAM2_PREDICTOR
    if not HAS_SAM2: return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        print(f"Loading SAM2 on {device}...")
        predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-base-plus")
        predictor.model.to(device)
        SAM2_PREDICTOR = predictor
        return SAM2_PREDICTOR
    except Exception as e:
        print(f"Error loading SAM2: {e}")
        return None

def robust_segmentation_redness(image: np.ndarray, allow_border_touch: bool = False) -> np.ndarray:
    """
    Segmentation 'Rougeur' pour trouver la boite englobante.
    Le fond est ROUGE, le têtard est GRIS/NOIR.
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
    b, g, r = cv2.split(image)


    red_f = r.astype(np.float32)
    gb_f = 0.5 * (g.astype(np.float32) + b.astype(np.float32))
    redness_f = red_f - gb_f  


    mn, mx = float(np.min(redness_f)), float(np.max(redness_f))
    if mx > mn:
        redness_u8 = ((redness_f - mn) * 255.0 / (mx - mn)).astype(np.uint8)
    else:
        redness_u8 = np.zeros_like(r, dtype=np.uint8)


    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    glare = ((v >= 240) & (s <= 80)).astype(np.uint8) * 255


    _, mask_bg = cv2.threshold(redness_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    mask_body = cv2.bitwise_not(mask_bg)
    mask_body[glare > 0] = 0

    h, w = mask_body.shape[:2]
    area = cv2.countNonZero(mask_body)
    if area > 0.35 * (h * w):

        hsv_fb = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        v_fb = hsv_fb[:, :, 2]
        mask_body = ((v_fb < 200).astype(np.uint8) * 255)


        mask_body[glare > 0] = 0



    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_body = cv2.morphologyEx(mask_body, cv2.MORPH_OPEN, kernel, iterations=2)
    mask_body = cv2.morphologyEx(mask_body, cv2.MORPH_CLOSE, kernel, iterations=5)


    k_break = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask_break = cv2.morphologyEx(mask_body, cv2.MORPH_OPEN, k_break, iterations=1)

    cnts, _ = cv2.findContours(mask_break, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(mask_body)  


    H, W = mask_body.shape[:2]
    img_area = float(H * W)


    hsv_seed = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_seed = hsv_seed[:, :, 2]
    thr = int(np.percentile(v_seed, 20))
    thr = max(30, min(thr, 120))
    dark_seed = ((v_seed <= thr).astype(np.uint8) * 255)

    k_seed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_seed = cv2.morphologyEx(dark_seed, cv2.MORPH_OPEN, k_seed, iterations=1)

    MIN_AREA_RATIO = BODY_MIN_AREA_RATIO
    MAX_AREA_RATIO = BODY_MAX_AREA_RATIO_TOP if allow_border_touch else BODY_MAX_AREA_RATIO

    best_c = None
    best_score = -1

    if cnts:
        MAX_BBOX_RATIO = 0.75
    
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area <= 1:
                continue


            x, y, w_box, h_box = cv2.boundingRect(c)



            if not allow_border_touch:
                BORDER = 8 
                if x <= BORDER or y <= BORDER or (x + w_box) >= (W - BORDER) or (y + h_box) >= (H - BORDER):
                    continue


            if max(w_box, h_box) > MAX_BBOX_RATIO * max(H, W):
                continue

            if max(w_box, h_box) < BODY_MIN_BBOX_RATIO * max(H, W):
                continue

            area_ratio = area / img_area
            if area_ratio < MIN_AREA_RATIO or area_ratio > MAX_AREA_RATIO:
                continue

            comp = np.zeros_like(mask_body)
            cv2.drawContours(comp, [c], -1, 255, -1)

            overlap = cv2.countNonZero(cv2.bitwise_and(comp, dark_seed))
            
            if area > 0:
                if (overlap / (area + 1e-6)) < BODY_MIN_DARK_FRAC:
                    continue



            score = overlap * 10 + area

            if score > best_score:
                best_score = score
                best_c = c


        if best_c is not None:

            seed = np.zeros_like(mask_body)
            cv2.drawContours(seed, [best_c], -1, 255, -1)




            num, labels, stats, _ = cv2.connectedComponentsWithStats((mask_body > 0).astype(np.uint8), connectivity=8)
            if num <= 1:
                final_mask = seed
            else:
                best_i = 1
                best_ov = -1
                seed01 = (seed > 0)
                for i in range(1, num):
                    comp01 = (labels == i)
                    ov = int(np.count_nonzero(comp01 & seed01))
                    if ov > best_ov:
                        best_ov = ov
                        best_i = i
                final_mask = (labels == best_i).astype(np.uint8) * 255


            k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, k_fill, iterations=2)


        if cv2.countNonZero(final_mask) > 0:
            if not _is_mask_size_valid(final_mask, allow_border_touch=allow_border_touch):
                return np.zeros_like(final_mask)
            
    return final_mask




def postprocess_body_mask(mask: np.ndarray, pre_mask: np.ndarray = None) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    mask_u8 = (mask > 0).astype(np.uint8) * 255

    pre_u8 = None
    if pre_mask is not None:
        if pre_mask.ndim == 3:
            pre_mask = pre_mask.squeeze()
        pre_u8 = (pre_mask > 0).astype(np.uint8) * 255


    kernel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask_dil = cv2.dilate(mask_u8, kernel_dil, iterations=1)


    if pre_u8 is not None:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_dil, connectivity=8)
        if num <= 1:
            combined = mask_dil
        else:
            best_i = 1
            best_overlap = -1
            for i in range(1, num):
                comp = (labels == i).astype(np.uint8) * 255
                overlap = cv2.countNonZero(cv2.bitwise_and(comp, pre_u8))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_i = i
            combined = (labels == best_i).astype(np.uint8) * 255
    else:
        combined = mask_dil


    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_clean = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=1)


    if pre_u8 is not None:
        a_pre = cv2.countNonZero(pre_u8)
        a_sam = cv2.countNonZero(mask_clean)
        if a_pre > 0 and a_sam < 0.85 * a_pre:
            k_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            sam_expand = cv2.dilate(mask_clean, k_rec, iterations=1)
            recover = cv2.bitwise_and(sam_expand, pre_u8)
            mask_clean = cv2.bitwise_or(mask_clean, recover)


    cnts, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final = np.zeros_like(mask_clean)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        cv2.drawContours(final, [c], -1, 255, -1)

    return final


def segment_tadpole_sam2(image: np.ndarray, debug: bool = False, allow_border_touch: bool = False) -> np.ndarray:
    """
    SAM2 guidé par bbox + points (centre/tête/queue) + points négatifs (reflets)
    + choix du meilleur masque par IoU avec pre_mask (au lieu de scores SAM)
    + fallback bbox large si masque trop petit
    + pare-choc final : retire reflets + garde seulement proche du pre_mask.
    """
    predictor = initialize_sam2()


    pre_mask = robust_segmentation_redness(image, allow_border_touch=allow_border_touch)

    if predictor is None:
        return pre_mask


    if image.ndim == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_bgr = image.copy()
    else:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    predictor.set_image(image_rgb)

    try:
        cnts, _ = cv2.findContours(pre_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        box_prompt = None
        point_coords = None
        point_labels = None

        h, w = image.shape[:2]
        pre01 = (pre_mask > 0)

        def clip_pt(p):
            return (int(np.clip(p[0], 0, w - 1)), int(np.clip(p[1], 0, h - 1)))

        def run_predict(box_arr, pts, labels):
            masks, scores, logits = predictor.predict(
                point_coords=pts,
                point_labels=labels,
                box=box_arr,
                multimask_output=True,
            )


            pre_area = float(np.count_nonzero(pre01))
            best_i = 0
            best_iou = -1.0

            for i in range(masks.shape[0]):
                m = masks[i].astype(bool)
                area = float(np.count_nonzero(m))
                if area < 1:
                    continue
                inter = float(np.count_nonzero(m & pre01))
                union = pre_area + area - inter
                iou = inter / (union + 1e-6)
                if iou > best_iou:
                    best_iou = iou
                    best_i = i

            if debug:
                print(f"SAM2 pick: best_iou={best_iou:.3f}, k={masks.shape[0]} masks")

            return masks[best_i]


        if cnts:
            c = max(cnts, key=cv2.contourArea)


            x, y, wb, hb = cv2.boundingRect(c)
            pad = max(30, int(0.12 * max(wb, hb)))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + wb + pad)
            y2 = min(h, y + hb + pad)
            box_prompt = np.array([x1, y1, x2, y2], dtype=np.float32)


            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
            else:
                cx, cy = (x + wb / 2.0), (y + hb / 2.0)

            rect = cv2.minAreaRect(c)
            (rcx, rcy), (rw, rh), angle = rect

            theta = np.deg2rad(angle)
            if rw < rh:
                theta += np.pi / 2.0

            dx, dy = float(np.cos(theta)), float(np.sin(theta))
            L = 0.45 * max(rw, rh)

            p_center = clip_pt((cx, cy))
            p_head = clip_pt((cx + dx * L, cy + dy * L))
            p_tail = clip_pt((cx - dx * L, cy - dy * L))

            pos_points = np.array([p_center, p_head, p_tail], dtype=np.float32)
            pos_labels = np.array([1, 1, 1], dtype=np.int32)


            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            s = hsv[:, :, 1]
            v = hsv[:, :, 2]
            glare = ((v >= 235) & (s <= 90)).astype(np.uint8)  
            k_gl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            glare = cv2.dilate(glare, k_gl, iterations=1)

            glare_roi = glare[y1:y2, x1:x2]
            ys, xs = np.where(glare_roi > 0)

            neg_points_list = []
            if len(xs) > 0:
                step = max(1, len(xs) // 4)
                for i in range(0, len(xs), step):
                    gx = int(xs[i] + x1)
                    gy = int(ys[i] + y1)
                    neg_points_list.append((gx, gy))
                    if len(neg_points_list) >= 4:
                        break

            if neg_points_list:
                neg_points = np.array([clip_pt(p) for p in neg_points_list], dtype=np.float32)
                neg_labels = np.zeros((len(neg_points),), dtype=np.int32)

                point_coords = np.vstack([pos_points, neg_points])
                point_labels = np.hstack([pos_labels, neg_labels])
            else:
                point_coords = pos_points
                point_labels = pos_labels

        else:
            point_coords = np.array([[w // 2, h // 2]], dtype=np.float32)
            point_labels = np.array([1], dtype=np.int32)
            box_prompt = None

        if debug:
            print(f"SAM2 Box: {box_prompt}")
            print(f"SAM2 Points: {point_coords.tolist()} Labels: {point_labels.tolist()}")


        best_mask = run_predict(box_prompt, point_coords, point_labels)


        a_pre = int(np.count_nonzero(pre01))

        def iou_with_pre(m_bool: np.ndarray) -> float:
            inter = int(np.count_nonzero(m_bool & pre01))
            union = int(np.count_nonzero(m_bool) + a_pre - inter)
            return inter / (union + 1e-6)

        best_bool = best_mask.astype(bool)
        a_sam = int(np.count_nonzero(best_bool))
        best_iou = iou_with_pre(best_bool) if a_pre > 0 else 0.0

        if a_pre > 0 and a_sam < 0.75 * a_pre and cnts:
            x, y, wb, hb = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            pad2 = max(50, int(0.20 * max(wb, hb)))
            x1 = max(0, x - pad2)
            y1 = max(0, y - pad2)
            x2 = min(w, x + wb + pad2)
            y2 = min(h, y + hb + pad2)
            box2 = np.array([x1, y1, x2, y2], dtype=np.float32)

            if debug:
                print(f"Fallback rerun (area too small): pre={a_pre}, sam={a_sam}, box2={box2}")

            best2 = run_predict(box2, point_coords, point_labels)
            best2_bool = best2.astype(bool)
            iou2 = iou_with_pre(best2_bool)

            if iou2 > best_iou:
                best_mask = best2
                best_iou = iou2


        if a_pre > 0 and best_iou < 0.10:
            if debug:
                print(f"IoU trop faible ({best_iou:.3f}) -> fallback pre_mask")
            return pre_mask


        final = postprocess_body_mask(best_mask, pre_mask=pre_mask)


        hsv2 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        s2 = hsv2[:, :, 1]
        v2 = hsv2[:, :, 2]


        pre_u8 = (pre01.astype(np.uint8) * 255)
        if cv2.countNonZero(pre_u8) > 0:
            k_pm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
            pre_margin = cv2.dilate(pre_u8, k_pm, iterations=1)
        else:
            pre_margin = None


        glare2 = ((v2 >= 245) & (s2 <= 70)).astype(np.uint8) * 255
        k_gl2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        glare2 = cv2.dilate(glare2, k_gl2, iterations=1)


        if pre_margin is not None:
            final[(glare2 > 0) & (pre_margin == 0)] = 0
        else:
            final[glare2 > 0] = 0


        if pre_margin is not None:
            a_pre = cv2.countNonZero(pre_u8)
            a_final = cv2.countNonZero(final)


            if a_pre > 0 and a_pre >= 0.60 * a_final:
                final = cv2.bitwise_and(final, pre_margin)


        cnts2, _ = cv2.findContours(final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean = np.zeros_like(final)
        if cnts2:
            c2 = max(cnts2, key=cv2.contourArea)
            cv2.drawContours(clean, [c2], -1, 255, -1)




        if cv2.countNonZero(clean) > 0 and not _is_mask_size_valid(clean, allow_border_touch=allow_border_touch):
            if cv2.countNonZero(pre_mask) > 0 and _is_mask_size_valid(pre_mask, allow_border_touch=allow_border_touch):
                return pre_mask
            return np.zeros_like(clean)
        return clean

    except Exception as e:
        print(f"SAM2 Error: {e}. Fallback Redness.")
        return pre_mask
