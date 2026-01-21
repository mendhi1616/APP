import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


from segmentation_body import robust_segmentation_redness
from eyes_detection import detect_eyes_ilastik
from stats import detect_outliers_zscore


input_path_top = r"C:\Users\User\Desktop\T4\Nouveau dossier\dessus\MC120008.JPG"
input_path_side = r"C:\Users\User\Desktop\T4\Nouveau dossier\cote\MC120007.JPG"

output_dir = r"C:\Users\User\Desktop\Nouveau dossier (4)\src\debug_output"
os.makedirs(output_dir, exist_ok=True)

ilastik_path = r"C:\Program Files\ilastik-1.4.1.post1-gpu\ilastik.exe"
ilastik_project_path = r"C:\Users\User\Desktop\Nouveau dossier (4)\models\eyes.ilp"



def save_report_multiview(top_img, side_img, e1, e2, iod_px):
    """Generates the multi-view fusion illustration (Section 3.5) [cite: 168]"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    labels = ["(A)", "(B)"]
    top_ann = top_img.copy()
    if e1 is not None and e2 is not None:
        cv2.line(top_ann, tuple(e1), tuple(e2), (0, 255, 0), 6)
    
    axes[0].imshow(cv2.cvtColor(top_ann, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"{labels[0]} TOP VIEW (Dorsal)\nMeasured IOD: {iod_px:.1f} px")
    axes[0].axis('off')
    axes[1].imshow(cv2.cvtColor(side_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"{labels[1]} SIDE VIEW (Lateral)\nTotal Length Extraction")
    axes[1].axis('off')
    
    plt.suptitle("Multi-view Fusion Strategy", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "report_multiview_fusion.png"), dpi=300)
    print("✅ Multi-view fusion image saved with labels (A, B).")


def display_results(img, final_mask, eye_mask_to_show, eye1, eye2, iod_val):
    """Displays the diagnostic figure with A-F labels [cite: 34, 82]"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    

    plot_info = [
        {"title": "Raw Image", "label": "(A)"},
        {"title": "Body Pre-mask", "label": "(B)"},
        {"title": "Final Body Mask", "label": "(C)"},
        {"title": "Inverted Mask", "label": "(D)"},
        {"title": "Eye Mask (Ilastik)", "label": "(E)"},
        {"title": "Segmentation + IOD", "label": "(F)"}
    ]

    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 1].imshow(robust_segmentation_redness(img), cmap='gray')
    axes[0, 2].imshow(final_mask, cmap='gray')
    inverted = cv2.bitwise_not(final_mask)
    axes[1, 0].imshow(inverted, cmap='gray')

    if eye_mask_to_show is not None:
        axes[1, 1].imshow(eye_mask_to_show, cmap='gray')
    else:
        axes[1, 1].imshow(np.zeros_like(final_mask), cmap='gray')
        axes[1, 1].text(0.5, 0.5, "Not detected", ha='center', color='red', transform=axes[1, 1].transAxes)


    seg_img = cv2.bitwise_and(img, img, mask=final_mask)
    if eye1 is not None and eye2 is not None:
        cv2.line(seg_img, tuple(eye1), tuple(eye2), (0, 255, 0), 4)

        mid = (int((eye1[0]+eye2[0])/2), int((eye1[1]+eye2[1])/2))
        cv2.putText(seg_img, f"{iod_val:.1f} px", (mid[0]-50, mid[1]-20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    axes[1, 2].imshow(cv2.cvtColor(seg_img, cv2.COLOR_BGR2RGB))


    for i, ax in enumerate(axes.ravel()):
        ax.set_title(f"{plot_info[i]['label']} {plot_info[i]['title']}", 
                     loc='center', fontsize=12, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


print("Processing images...")
img_top = cv2.imread(input_path_top)
mask_top = robust_segmentation_redness(img_top, allow_border_touch=True)
e1, e2, iod_px, status, eye_mask = detect_eyes_ilastik(img_top, mask_top, ilastik_path, ilastik_project_path)

img_side = cv2.imread(input_path_side)
mask_side = robust_segmentation_redness(img_side, allow_border_touch=False)


save_report_multiview(img_top, img_side, e1, e2, iod_px)
display_results(img_top, mask_top, eye_mask, e1, e2, iod_px)