import streamlit as st
import pandas as pd
import plotly.express as px
import os
import tempfile
from typing import List, Dict, Any
import numpy as np
import unicodedata


from eyes_detection import analyze_tadpole_microscope
from egg_counting import analyze_eggs
from stats import calculate_significant_stats
from report import generate_pdf_report
from ui import setup_sidebar, display_results


CONDITION_COLOR_MAP = {
    "EH": "#1f77b4",
    "EL": "#ff7f0e",
    "EM": "#2ca02c",
    "Témoin": "#d62728",
    "temoin": "#d62728",
    "T": "#d62728",
}


CONTROL_GROUP_ALIASES = {
    "temoin": "Témoin",
    "témoin": "Témoin",
    "t": "Témoin"
}

import re
from pathlib import Path

def parse_path_metadata(path: str):
    """
    Déduit (stage, condition, replicat) à partir du chemin,
    en ignorant le dossier de vue (dessus/cote/dessous) s’il existe.

    Exemples supportés :
    - .../biométrie/fécondation II/EH/T1/cote/img.jpg
    - .../results/fécondation II/EH/T1/cote/img.jpg   (sans biométrie)
    - .../fécondation II/EH/T1/img.jpg
    """
    p = Path(path)
    parts = list(p.parts)


    dirs = parts[:-1]


    idx_bio = None
    for i, part in enumerate(dirs):
        if part.lower() in ("biométrie", "biometrie"):
            idx_bio = i
            break
    if idx_bio is not None:
        dirs = dirs[idx_bio + 1 :]


    def _norm_token(s: str) -> str:
        s = s.strip().lower()
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
        return s

    def _is_view(tok: str) -> bool:
        t = _norm_token(tok)
        return t in {"dessus", "top", "vue_dessus", "overhead", "cote", "side", "lateral", "profil", "profile", "dessous", "under", "bottom", "ventral"}

    def _is_replicat(tok: str) -> bool:
        return re.fullmatch(r"[Tt]\d+", tok) is not None

    stage = "Inconnu"
    condition = "Inc"
    replicat = "Inconnu"


    if len(dirs) >= 1 and _is_view(dirs[-1]):
        dirs = dirs[:-1]


    if len(dirs) >= 1 and _is_replicat(dirs[-1]):
        replicat = dirs[-1]
        dirs = dirs[:-1]


    if len(dirs) >= 1:
        condition = dirs[-1]
        dirs = dirs[:-1]


    if len(dirs) >= 1:
        stage = dirs[-1]

    return stage, condition, replicat


def _norm_token(s: str) -> str:
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return s

def infer_vue_from_path(path: str) -> str:
    """
    Déduit la vue à partir des dossiers du chemin :
    - dessus/top -> "dessus"
    - cote/lateral/side -> "cote"
    - dessous/bottom/ventral -> "dessous"
    """
    parts = [ _norm_token(p) for p in Path(path).parts ]

    dessus = {"dessus", "top", "vue_dessus", "overhead"}
    cote = {"cote", "cote", "cote", "lateral", "side", "profil", "profile"}
    dessous = {"dessous", "under", "bottom", "ventral"}


    for p in reversed(parts[:-1]):
        if p in dessus:
            return "dessus"
        if p in cote:
            return "cote"
        if p in dessous:
            return "dessous"

    return "inconnu"


def add_significance_annotations(
    fig,
    df_analysis: pd.DataFrame,
    df_stats: pd.DataFrame,
    measure_col: str,
    control_group: str,
):
    """
    Ajoute des barres + étoiles de significativité sur un graphique Plotly
    à partir de df_stats (résultat de calculate_significant_stats).
    On suppose que chaque ligne correspond à "control_group vs autre condition".
    """

    if df_stats is None or df_stats.empty:
        return fig

    condition_col = None
    for candidate in ["Condition", "Condition_Test", "Condition Cond.", "Cond", "Condition_Comparée"]:
        if candidate in df_stats.columns:
            condition_col = candidate
            break

    if condition_col is None and "Comparaison" in df_stats.columns:
        def extract_condition(comp, control=control_group):
            if isinstance(comp, str) and "vs" in comp:
                a, b = [c.strip() for c in comp.split("vs")]
                if a == control:
                    return b
                elif b == control:
                    return a
            return None

        df_stats = df_stats.copy()
        df_stats["Condition"] = df_stats["Comparaison"].apply(extract_condition)
        condition_col = "Condition"

    if condition_col is None:
        return fig

    signif_col = None
    for candidate in ["Significativité", "Signif.", "Signif", "Significance", "Stars"]:
        if candidate in df_stats.columns:
            signif_col = candidate
            break

    if signif_col is None:
        return fig

    used_offsets = 0
    for _, row in df_stats.iterrows():
        cond = row[condition_col]
        stars = row[signif_col]

        if cond is None or pd.isna(cond):
            continue
        if isinstance(stars, str) and stars.lower() == "ns":
            continue

        y_control = df_analysis[df_analysis["Condition"] == control_group][measure_col]
        y_cond = df_analysis[df_analysis["Condition"] == cond][measure_col]

        if y_control.empty or y_cond.empty:
            continue

        y_max = max(y_control.max(), y_cond.max())
        y_bar = y_max * (1.05 + 0.08 * used_offsets)
        used_offsets += 1

        x0 = control_group
        x1 = cond

        fig.add_shape(
            type="line",
            x0=x0,
            x1=x1,
            xref="x",
            y0=y_bar,
            y1=y_bar,
            yref="y",
            line=dict(
                width=3,       
                color="white",  
            ),
        )

        fig.add_shape(
            type="line",
            x0=x0,
            x1=x0,
            xref="x",
            y0=y_bar,
            y1=y_bar * 0.995,
            yref="y",
            line=dict(
                width=3,
                color="white",
            ),
        )

        fig.add_shape(
            type="line",
            x1=x1,
            x0=x1,
            xref="x",
            y0=y_bar,
            y1=y_bar * 0.995,
            yref="y",
            line=dict(
                width=3,
                color="white",
            ),
        )

        fig.add_annotation(
        x=x0,
        y=y_bar,
        text=str(stars),
        showarrow=False,
        yshift=6,
        font=dict(
            color="white",  
            size=20,         
            family="Arial",  
        ),
    )

    return fig


def get_image_files(input_path: str) -> List[str]:
    """
    Récupère la liste des chemins d'images à partir d'un dossier, en évitant
    de relire les sorties générées (annotated/debug/output/etc.) qui causent
    des analyses en double/triple.
    """
    files: List[str] = []


    SKIP_DIRS = {
        "annotated", "debug", "debug_fails", "fails", "fail",
        "output", "outputs", "export", "exports", "reports", "report",
        "__pycache__", ".git", ".idea", ".vscode",
        "checkpoints", "models"
    }


    SKIP_FILENAMES = {
        "mask_body_sam2.png",
        "final_output.png",
        "ilastik_eye_prob.png",
        "ilastik_eye_mask.png",
    }

    for r, dirs, fns in os.walk(input_path):

        dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS]

        for fn in fns:
            low = fn.lower()
            if low in SKIP_FILENAMES:
                continue


            if low.endswith((".jpg", ".jpeg", ".tif", ".tiff", ".png")):
                files.append(os.path.join(r, fn))


    files = sorted({str(Path(p).resolve()) for p in files})
    return files


def process_tadpole_image(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Traite une seule image de têtard et retourne un dictionnaire de résultats."""
    name = os.path.basename(path)
    stage, cond, tank = parse_path_metadata(path)
    cond_normalized = CONTROL_GROUP_ALIASES.get(cond.lower(), cond)
    stage_normalized = stage.strip()

    vue = infer_vue_from_path(path)


    zoom_top = float(params.get("zoom_top", 1.0) or 1.0)
    if zoom_top <= 0:
        zoom_top = 1.0

    px_to_mm = float(params["pixel_mm_ratio"])
    if vue == "dessus":
        px_to_mm = px_to_mm / zoom_top

    try:
        processed_img, len_px, eyes_px, snout_px, msg, orientation = analyze_tadpole_microscope(
            path,
            debug=False,
            ilastik_binary_path=params.get("ilastik_path"),
            ilastik_project_path=params.get("ilastik_project"),
            eyes_only=(vue == "dessus"),
            length_only=(vue in ["cote"]),
        )




        msg_raw = msg
        zoom_used = "unknown"
        px_per_mm_used = np.nan

        if isinstance(msg, str) and "|zoom=" in msg:
            parts = msg.split("|")
            msg = parts[0]  
            for p in parts[1:]:
                p = p.strip()
                if p.startswith("zoom="):
                    zoom_used = p.split("=", 1)[1].strip()
                elif p.startswith("px_per_mm="):
                    try:
                        px_per_mm_used = float(p.split("=", 1)[1].strip())
                    except Exception:
                        px_per_mm_used = np.nan


        if vue == "dessus" and px_per_mm_used == px_per_mm_used and px_per_mm_used > 0:
            px_to_mm = 1.0 / float(px_per_mm_used)




        corps_mm = np.nan
        total_mm = np.nan
        eyes_mm = np.nan
        snout_mm = np.nan
        ratio = np.nan
        ratio_en = np.nan


        if vue == "dessus":
            corps_mm = np.nan
            total_mm = np.nan
  
            eyes_mm = eyes_px * px_to_mm if eyes_px and eyes_px > 0 else np.nan
            snout_mm = snout_px * px_to_mm if snout_px and snout_px > 0 else np.nan




            MAX_SNOT_MM = float(os.getenv("MAX_SNOT_MM", "0.8"))
            if snout_mm == snout_mm and snout_mm > MAX_SNOT_MM:
                snout_mm = np.nan
                msg_raw = f"{msg_raw}|snout_filtered_gt_{MAX_SNOT_MM}"


        else:


            PX_PER_MM_X1 = 167.0
            PX_PER_MM_X2 = 334.0


            MIN_TOTAL_MM = float(os.getenv("MIN_TOTAL_MM", "5.0"))
            MAX_TOTAL_MM = float(os.getenv("MAX_TOTAL_MM", "12.0"))

            def _compute_total_mm(px_per_mm: float) -> float:
                if not (len_px and len_px > 0):
                    return np.nan
                corps = float(len_px) / px_per_mm
                return corps * float(params["facteur_queue"])

            total_x1 = _compute_total_mm(PX_PER_MM_X1)
            total_mm = total_x1
            px_per_mm_used = PX_PER_MM_X1
            zoom_used = "x1"


            in_x1 = (total_x1 == total_x1) and (MIN_TOTAL_MM <= total_x1 <= MAX_TOTAL_MM)
            total_x2 = _compute_total_mm(PX_PER_MM_X2)
            in_x2 = (total_x2 == total_x2) and (MIN_TOTAL_MM <= total_x2 <= MAX_TOTAL_MM)

            if (not in_x1) and in_x2:
                total_mm = total_x2
                px_per_mm_used = PX_PER_MM_X2
                zoom_used = "x2"


            corps_mm = (float(len_px) / px_per_mm_used) if (len_px and len_px > 0) else np.nan
            px_to_mm = 1.0 / float(px_per_mm_used)


            MIN_TOTAL_MM = float(os.getenv("MIN_TOTAL_MM", "5.5"))   # pour éliminer 4.16
            MAX_TOTAL_MM = float(os.getenv("MAX_TOTAL_MM", "12.0"))


            if total_mm == total_mm and (total_mm < MIN_TOTAL_MM or total_mm > MAX_TOTAL_MM):
                msg = f"Rejected: total out of range ({total_mm:.2f}mm)"
                corps_mm = np.nan
                total_mm = np.nan
                eyes_mm = np.nan
                snout_mm = np.nan
                ratio = np.nan
                ratio_en = np.nan


        return {
            "Fécondation": stage_normalized,
            "Condition": cond_normalized,
            "Réplicat": tank,
            "Vue": vue,
            "Pixel_to_mm": px_to_mm,
            "Fichier": name,
            "Corps_mm": round(float(corps_mm), 3) if corps_mm == corps_mm else np.nan,
            "Total_Estimé_mm": round(float(total_mm), 3) if total_mm == total_mm else np.nan,
            "Dist_Yeux_mm": round(float(eyes_mm), 3) if eyes_mm == eyes_mm else np.nan,
            "Dist_Nez_mm": round(float(snout_mm), 3) if snout_mm == snout_mm else np.nan,
            "Rapport": ratio,
            "Rapport_EN": ratio_en,
            "Statut": msg,
            "Statut_Raw": msg_raw,
            "Zoom_Used": zoom_used,
            "PxPerMM_Used": px_per_mm_used,
            "Chemin_Complet": path,
            "Image_Annotée": processed_img,
        }

    except Exception as e:
        return {
            "Fécondation": stage_normalized,
            "Condition": cond_normalized,
            "Réplicat": tank,
            "Vue": vue,
            "Pixel_to_mm": px_to_mm,
            "Fichier": name,
            "Corps_mm": np.nan,
            "Total_Estimé_mm": np.nan,
            "Dist_Yeux_mm": np.nan,
            "Dist_Nez_mm": np.nan,
            "Rapport": np.nan,
            "Rapport_EN": np.nan,
            "Statut": f"Erreur: {str(e)}",
            "Chemin_Complet": path,
            "Image_Annotée": None,
        }


def process_egg_image(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    name = os.path.basename(path)
    stage, cond, tank = parse_path_metadata(path)

    cond_normalized = CONTROL_GROUP_ALIASES.get(cond.lower(), cond)
    stage_normalized = stage.strip()

    try:
        processed_img, fecondes, non_fecondes, msg = analyze_eggs(path, debug=False)

        total = fecondes + non_fecondes
        fertilization_rate = (fecondes / (fecondes + non_fecondes)) * 100 if total > 0 else 0.0

        return {
            "Fécondation": stage_normalized,
            "Condition": cond_normalized,
            "Réplicat": tank,
            "Fichier": name,
            "Oeufs_Fecondes": fecondes,
            "Oeufs_Non_Fecondes": non_fecondes,
            "Taux_Fecondation": round(fertilization_rate, 2),
            "Statut": msg,
            "Orientation": "n/a",
            "Chemin_Complet": path,
            "Image_Annotée": processed_img,
        }

    except Exception as e:
        return {
            "Fécondation": stage_normalized,
            "Condition": cond_normalized,
            "Réplicat": tank,
            "Fichier": name,
            "Oeufs_Fecondes": 0,
            "Oeufs_Non_Fecondes": 0,
            "Taux_Fecondation": 0.0,
            "Statut": f"Erreur: {str(e)}",
            "Orientation": "error",
            "Chemin_Complet": path,
            "Image_Annotée": None,
        }


def run_analysis(files: List[str], params: Dict[str, Any]):
    progress = st.progress(0)
    status = st.empty()
    results = []

    analysis_function = process_tadpole_image
    if params["mode_analyse"] == "Œufs (Fécondation)":
        analysis_function = process_egg_image

    for i, path in enumerate(files):
        name = os.path.basename(path)
        status.text(f"Analyse : {name}")
        results.append(analysis_function(path, params))
        progress.progress((i + 1) / len(files))

    st.session_state.df_resultats = pd.DataFrame(results)
    status.text("✅ Terminé !")

def main():
    st.set_page_config(page_title="Xenopus Analysis Tool", layout="wide", page_icon="🐸")
    st.title("🐸 Xenopus Morphometric Mendhi APP")

    if 'df_resultats' not in st.session_state:
        st.session_state.df_resultats = None

    params = setup_sidebar()

    try:
        in_dir = Path(params["dossier_input"]).resolve()
        out_dir = Path(params["dossier_output"]).resolve()
        if str(out_dir).startswith(str(in_dir)):
            st.warning(
                "Attention : le dossier de sortie est à l’intérieur du dossier d’entrée. "
                "Cela peut provoquer des analyses en double/triple. "
                "Choisis un dossier de sortie séparé."
            )
    except Exception:
        pass


    run_clicked = st.sidebar.button("Lancer l'analyse", use_container_width=True)
    if run_clicked:
        if params["uploaded_file"]:
            uploaded = params["uploaded_file"]
            suffix = ".jpg"
            if hasattr(uploaded, "name") and isinstance(uploaded.name, str) and "." in uploaded.name:
                suffix = "." + uploaded.name.split(".")[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                files = [tmp.name]
        else:
            if not os.path.exists(params["dossier_input"]):
                st.error(f"Dossier d'entrée introuvable: {params['dossier_input']}")
                return
            files = get_image_files(params["dossier_input"])
            files = sorted(set(files))  

        if not files:
            st.error("**Aucune image (.jpg, .png, .jpeg) trouvée.**")
            return

        run_analysis(files, params)

    if st.session_state.df_resultats is not None:
        df_final, col_export_pdf = display_results(st.session_state.df_resultats, params["dossier_output"], params["mode_analyse"])

        df_clean = df_final.copy()


        if "Vue" not in df_clean.columns and "Chemin_Complet" in df_clean.columns:
            df_clean["Vue"] = df_clean["Chemin_Complet"].apply(infer_vue_from_path)


        if "Vue" in df_clean.columns:
            st.subheader("Répartition des images par vue")
            st.dataframe(
                df_clean["Vue"].value_counts().rename_axis("Vue").reset_index(name="N"),
                hide_index=True,
                use_container_width=True,
            )


            n_total = len(df_final)
            n_kept = len(df_clean)
            if n_total > n_kept:
                st.warning(
                    f"Exclusion des données invalides : {n_total - n_kept} images ignorées "
                    f"(yeux non détectés ou distance yeux = 0)."
                )




            if all(col in df_clean.columns for col in ["Fécondation", "Condition", "Réplicat"]):
                numeric_cols = df_clean.select_dtypes(include="number").columns
                df_clean_grouped = (
                    df_clean
                    .groupby(["Fécondation", "Condition", "Réplicat"], as_index=False)[numeric_cols]
                    .mean()
                )



                    
            if not df_clean.empty and "Condition" in df_clean.columns and "Rapport" in df_clean.columns:
                st.divider()
                st.header("3. Analyse Statistique Automatisée")
                stages = ["Toutes"]
                if "Fécondation" in df_clean.columns:
                    stages += sorted(df_clean["Fécondation"].unique())

                col_graph, col_stats = st.columns([2, 1])

                with col_graph:
                    st.subheader("Distribution morphométrique")
                    def _has_values(df, col):
                        return col in df.columns and df[col].dropna().gt(0).any()

                    measure_options = []
                    for m in ["Total_Estimé_mm", "Corps_mm", "Dist_Yeux_mm", "Dist_Nez_mm"]:
                        if _has_values(df_clean, m):
                            measure_options.append(m)


                    has_len = ("Vue" in df_clean.columns) and df_clean.loc[df_clean["Vue"].isin(["cote", "dessous"]), "Total_Estimé_mm"].dropna().gt(0).any()
                    has_eyes = ("Vue" in df_clean.columns) and df_clean.loc[df_clean["Vue"] == "dessus", "Dist_Yeux_mm"].dropna().gt(0).any()
                    if has_len and has_eyes:
                        measure_options.append("Rapport_Composite")

                    has_nose = ("Vue" in df_clean.columns) and df_clean.loc[df_clean["Vue"] == "dessus", "Dist_Nez_mm"].dropna().gt(0).any()
                    if has_len and has_nose:
                        measure_options.append("Rapport_EN_Composite")


                    if not measure_options:
                        measure_options = ["Total_Estimé_mm"]  # fallback
                    selected_measure = st.selectbox("Mesure :", measure_options, index=0)
                    selected_stage = st.selectbox(
                        "Fécondation / Stade analysé :",
                        stages,
                        index=0,
                    )

                if selected_stage != "Toutes" and "Fécondation" in df_clean.columns:
                    df_analysis = df_clean[df_clean["Fécondation"] == selected_stage].copy()
                else:
                    df_analysis = df_clean.copy()

                df_before = df_analysis.copy()

                if selected_measure in ["Dist_Yeux_mm", "Dist_Nez_mm"]:

                    if "Vue" in df_analysis.columns:
                        df_analysis = df_analysis[df_analysis["Vue"] == "dessus"].copy()
                    df_analysis = df_analysis[df_analysis[selected_measure].notna() & (df_analysis[selected_measure] > 0)].copy()

                elif selected_measure in ["Total_Estimé_mm", "Corps_mm"]:

                    if "Vue" in df_analysis.columns:
                        df_analysis = df_analysis[df_analysis["Vue"].isin(["cote", "dessous", "inconnu"])].copy()
                    df_analysis = df_analysis[df_analysis[selected_measure].notna() & (df_analysis[selected_measure] > 0)].copy()

                elif selected_measure in ["Rapport_Composite", "Rapport_EN_Composite"]:

                    keys = [k for k in ["Fécondation", "Condition", "Réplicat"] if k in df_analysis.columns]


                    df_len = df_analysis.copy()
                    if "Vue" in df_len.columns:
                        df_len = df_len[df_len["Vue"].isin(["cote", "dessous"])]
                    df_len = df_len[df_len["Total_Estimé_mm"].notna() & (df_len["Total_Estimé_mm"] > 0)]
                    df_len = df_len.groupby(keys, as_index=False)["Total_Estimé_mm"].median().rename(columns={"Total_Estimé_mm": "_Total_mm"})


                    df_eye = df_analysis.copy()
                    if "Vue" in df_eye.columns:
                        df_eye = df_eye[df_eye["Vue"] == "dessus"]

                    if selected_measure == "Rapport_Composite":
                        df_eye = df_eye[df_eye["Dist_Yeux_mm"].notna() & (df_eye["Dist_Yeux_mm"] > 0)]
                        df_eye = df_eye.groupby(keys, as_index=False)["Dist_Yeux_mm"].median().rename(columns={"Dist_Yeux_mm": "_Eye_mm"})
                        df_merge = df_len.merge(df_eye, on=keys, how="inner")
                        df_merge["Rapport_Composite"] = df_merge["_Eye_mm"] / df_merge["_Total_mm"]
                    else:
                        df_eye = df_eye[df_eye["Dist_Nez_mm"].notna() & (df_eye["Dist_Nez_mm"] > 0)]
                        df_eye = df_eye.groupby(keys, as_index=False)["Dist_Nez_mm"].median().rename(columns={"Dist_Nez_mm": "_Nose_mm"})
                        df_merge = df_len.merge(df_eye, on=keys, how="inner")
                        df_merge["Rapport_EN_Composite"] = df_merge["_Nose_mm"] / df_merge["_Total_mm"]

                    df_analysis = df_merge.copy()


                excluded = len(df_before) - len(df_analysis)
                if excluded > 0 and selected_measure not in ["Rapport_Composite", "Rapport_EN_Composite"]:
                    st.info(f"Filtrage automatique : {excluded} images exclues pour '{selected_measure}' (vue non correspondante ou valeur manquante).")

                if df_analysis.empty:
                    st.warning("Aucune donnée valide après filtrage / construction (vue + mesure). Vérifie tes dossiers et la détection.")
                    return



                excluded = len(df_before) - len(df_analysis)
                if excluded > 0:
                    st.info(f"Filtrage automatique : {excluded} images exclues pour la mesure '{selected_measure}' (vue non correspondante ou valeur manquante).")
                if df_analysis.empty:
                    st.warning("Aucune donnée valide après filtrage (vue + mesure). Vérifie tes dossiers 'dessus/cote/dessous' et/ou la détection.")
                    return


                preferred_order = ["Témoin", "EL", "EM", "EH"]

                present = df_analysis["Condition"].dropna().astype(str).unique().tolist()
                order = [c for c in preferred_order if c in present] + [c for c in sorted(present) if c not in preferred_order]


                extras = [c for c in order if c not in preferred_order]
                if extras:
                    st.warning(
                        "Groupes non standards détectés dans 'Condition' : "
                        f"{', '.join(extras)}. "
                        "Utilise les filtres ci-dessous pour ne garder que les groupes utiles."
                    )


                control_index = 0
                if "Témoin" in order:
                    control_index = order.index("Témoin")

                with col_stats:
                    st.subheader("Tests de Significativité 🧪")
                    control_group = st.selectbox("Groupe Témoin :", order, index=control_index)

                    hide_non_standard = st.checkbox(
                        "Masquer les groupes non standards (recommandé)",
                        value=True,
                        help="Masque les catégories hors Témoin/EL/EM/EH (ex: 1..10) si elles apparaissent dans 'Condition'.",
                    )

                    default_groups = [c for c in preferred_order if c in order]
                    if not default_groups:
                        default_groups = order

                    compare_groups = st.multiselect(
                        "Groupes à afficher / comparer :",
                        options=order,
                        default=default_groups,
                    )


                if hide_non_standard:
                    allowed = set(preferred_order)
                    allowed.add(control_group)  
                    df_analysis = df_analysis[df_analysis["Condition"].astype(str).isin(allowed)].copy()
                    order = [c for c in order if c in allowed]


                if control_group not in compare_groups:
                    compare_groups = [control_group] + compare_groups

                df_analysis = df_analysis[df_analysis["Condition"].astype(str).isin(compare_groups)].copy()
                order = [c for c in order if c in compare_groups]


                df_stats = calculate_significant_stats(df_analysis, selected_measure, control_group=control_group)

                fig = px.box(
                    df_analysis,
                    x="Condition",
                    y=selected_measure,
                    color="Condition",
                    points="all",
                    title=f"Comparaison {control_group} vs groupes sélectionnés ({selected_measure})",
                    color_discrete_map=CONDITION_COLOR_MAP,
                    category_orders={"Condition": order},
                )

                fig = add_significance_annotations(
                    fig,
                    df_analysis=df_analysis,
                    df_stats=df_stats,
                    measure_col=selected_measure,
                    control_group=control_group,
                )

                with col_graph:
                    st.plotly_chart(fig, use_container_width=True)

                with col_stats:
                    if df_stats is not None and not df_stats.empty:
                        st.dataframe(df_stats, hide_index=True)

                with col_export_pdf:
                    if st.button("📄 Exporter Rapport PDF"):
                        path_pdf = os.path.join(params["dossier_output"], "Rapport_Analyse.pdf")

                        if generate_pdf_report(df_analysis, df_stats, path_pdf):
                            st.success(f"Rapport PDF généré : {path_pdf}")
                        else:
                            st.error("Erreur lors de la génération du PDF.")

        elif params["mode_analyse"] == "Œufs (Fécondation)":
            df_clean = df_final[df_final["Oeufs_Fecondes"] > 0] if "Oeufs_Fecondes" in df_final.columns else df_final
            if not df_clean.empty and "Condition" in df_clean.columns and "Taux_Fecondation" in df_clean.columns:
                st.divider()
                st.header("3. Analyse Statistique Automatisée")

                stages = ["Toutes"]
                if "Fécondation" in df_clean.columns:
                    stages += sorted(df_clean["Fécondation"].unique())

                col_graph, col_stats = st.columns([2, 1])

                with col_graph:
                    st.subheader("Distribution du Taux de Fécondation")
                    selected_stage = st.selectbox(
                        "Fécondation / Stade analysé :",
                        stages,
                        index=0,
                    )

                if selected_stage != "Toutes" and "Fécondation" in df_clean.columns:
                    df_analysis = df_clean[df_clean["Fécondation"] == selected_stage].copy()
                else:
                    df_analysis = df_clean.copy()

                unique_conditions = sorted(df_analysis["Condition"].unique())
                control_index = 0
                if "Témoin" in unique_conditions:
                    control_index = unique_conditions.index("Témoin")

                with col_stats:
                    st.subheader("Tests de Significativité 🧪")
                    control_group = st.selectbox("Groupe Témoin :", unique_conditions, index=control_index)

                df_stats = calculate_significant_stats(df_analysis, "Taux_Fecondation", control_group=control_group)


                df_plot = (
                    df_analysis
                    .groupby("Condition", as_index=False)["Taux_Fecondation"]
                    .median()
                )

                fig = px.bar(
                    df_plot,
                    x="Condition",
                    y="Taux_Fecondation",
                    color="Condition",
                    title="Comparaison du Taux de Fécondation (médiane par condition)",
                    color_discrete_map=CONDITION_COLOR_MAP,
                )


                fig.update_yaxes(title="Taux de fécondation (%)", range=[0, 100])


                fig = add_significance_annotations(
                    fig,
                    df_analysis=df_analysis,
                    df_stats=df_stats,
                    measure_col="Taux_Fecondation",
                    control_group=control_group,
                )

                with col_graph:
                    st.plotly_chart(fig, use_container_width=True)

                with col_stats:
                    if df_stats is not None and not df_stats.empty:
                        st.dataframe(df_stats, hide_index=True)


    
if __name__ == "__main__":
    main()
