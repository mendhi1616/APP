import os
import io
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
import streamlit as st

from utils import ensure_dir




DEFAULT_ILASTIK_BINARY = r"C:\Program Files\ilastik-1.4.1.post1-gpu\ilastik.exe"
DEFAULT_ILASTIK_PROJECT = r"C:\Users\User\Desktop\ST\models\eyes.ilp"


def _init_default(key: str, value: Any) -> None:
    """Initialize a Streamlit session_state key once (prevents reset on rerun)."""
    if key not in st.session_state:
        st.session_state[key] = value


def _path_status(path: str) -> bool:
    try:
        return bool(path) and os.path.exists(path)
    except Exception:
        return False


def setup_sidebar() -> Dict[str, Any]:
    """Configure la barre latérale avec tous les paramètres de l'application."""
    st.sidebar.header("⚙️ Paramètres")


    st.sidebar.subheader("Mode d'Analyse")
    mode_analyse = st.sidebar.radio(
        "Que veux-tu analyser ?",
        ["Têtards (Morphométrie)", "Œufs (Fécondation)"],
        key="mode_analyse",
    )


    default_input_path = os.path.join(os.getcwd(), "data", "raw", "biométrie")
    if not os.path.exists(default_input_path):
        default_input_path = os.getcwd()

    default_results_path = os.path.join(os.getcwd(), "results")

    _init_default("dossier_input", default_input_path)
    _init_default("dossier_output", default_results_path)

    st.sidebar.subheader("Dossiers")
    dossier_input = st.sidebar.text_input(
        "Dossier Images (Entrée) :",
        key="dossier_input",
        help="Chemin vers le dossier contenant les images à analyser.",
    )

    dossier_output = st.sidebar.text_input(
        "Dossier Résultats (Sortie) :",
        key="dossier_output",
        help="Chemin où les rapports (Excel, PDF) seront sauvegardés.",
    )


    st.sidebar.divider()
    st.sidebar.subheader("Configuration Avancée")

    default_ilastik = os.getenv("ILASTIK_PATH")
    if not default_ilastik:
        default_ilastik = DEFAULT_ILASTIK_BINARY if os.name == "nt" else "ilastik"

    default_project = os.getenv("ILASTIK_PROJECT")
    if not default_project:
        default_project = DEFAULT_ILASTIK_PROJECT if os.name == "nt" else "eyes.ilp"

    _init_default("ilastik_path", default_ilastik)
    _init_default("ilastik_project", default_project)

    ilastik_path = st.sidebar.text_input(
        "Chemin Exécutable Ilastik :",
        key="ilastik_path",
        help="Chemin complet vers l'exécutable Ilastik. Requis pour la détection des yeux.",
    )

    ilastik_project = st.sidebar.text_input(
        "Projet Ilastik (.ilp) :",
        key="ilastik_project",
        help="Chemin vers le fichier projet Ilastik (.ilp).",
    )


    st.sidebar.divider()
    st.sidebar.subheader("Analyse d'un Fichier Unique")
    uploaded_file = st.sidebar.file_uploader(
        "Ou charge une image ici :",
        type=[".jpg", ".png", ".jpeg"],
        key="uploaded_file",
    )


    st.sidebar.divider()
    st.sidebar.subheader("Paramètres Scientifiques")

    _init_default("pixel_mm_ratio", 1.0/167.0)
    _init_default("facteur_queue", 1.0)
    _init_default("zoom_top", 2.0)

    pixel_mm_ratio = st.sidebar.number_input(
        "Calibration (mm/pixel) — vue d'ensemble (x1)",
        value=float(st.session_state["pixel_mm_ratio"]),
        format="%.9f",
        help="Conversion pixels → mm pour les images vue d'ensemble (x1). Référence : 1mm = 167px.",
        key="pixel_mm_ratio",
    )

    facteur_queue = st.sidebar.slider(
        "Facteur Queue",
        1.0,
        4.0,
        float(st.session_state["facteur_queue"]),
        0.1,
        help="Facteur allométrique (longueur totale = corps * facteur).",
        key="facteur_queue",
    )

    zoom_top = st.sidebar.number_input(
        "Zoom vue dessus (x)",
        value=float(st.session_state["zoom_top"]),
        min_value=1.0,
        step=0.1,
        help="Typiquement x2 pour tes vues dessus (yeux/intestin).",
        key="zoom_top",
    )

    st.sidebar.caption(
        f"mm/px top-view ≈ {pixel_mm_ratio / max(zoom_top, 1e-6):.6f}"
    )

    params = {
        "mode_analyse": mode_analyse,
        "dossier_input": dossier_input,
        "dossier_output": dossier_output,
        "uploaded_file": uploaded_file,
        "pixel_mm_ratio": pixel_mm_ratio,
        "facteur_queue": facteur_queue,
        "zoom_top": zoom_top,
        "ilastik_path": ilastik_path,
        "ilastik_project": ilastik_project,
    }

    return params


def _is_success(status: Any) -> bool:
    """Interprétation robuste du champ Statut/Status."""
    if status is None:
        return False
    s = str(status).strip().lower()
    return s.startswith("success") or s == "ok"

def _norm_view_token(s: str) -> str:
    s = str(s).strip().lower()

    if s in {"top", "vue_dessus", "overhead"}:
        return "dessus"
    if s in {"side", "profil", "profile", "lateral"}:
        return "cote"
    if s in {"bottom", "under", "ventral"}:
        return "dessous"
    return s

def infer_specimen_id_from_path(path: str) -> str:
    """
    Construit un Specimen_ID stable à partir du chemin :
    - retire le dossier de vue (dessus/cote/dessous) s'il existe
    - concatène le dossier parent + le nom de fichier (sans extension)
    Exemple:
      .../EH/T1/dessus/MC120001.JPG -> .../EH/T1/MC120001
    """
    try:
        p = Path(path)
        stem = p.stem
        dirs = list(p.parts[:-1]) 
        if dirs and _norm_view_token(dirs[-1]) in {"dessus", "cote", "dessous"}:
            dirs = dirs[:-1]
        return str(Path(*dirs) / stem)
    except Exception:
        return str(Path(path).stem)

def build_merged_by_specimen(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    1 ligne = 1 spécimen (fusion dessus/cote/dessous)
    - Yeux/Nez pris sur 'dessus'
    - Longueur (Corps/Total) prise sur 'cote' prioritaire, sinon 'dessous'
    """
    df = df_raw.copy()

    if "Specimen_ID" not in df.columns:
        if "Chemin_Complet" in df.columns:
            df["Specimen_ID"] = df["Chemin_Complet"].apply(infer_specimen_id_from_path)
        else:
            df["Specimen_ID"] = df["Fichier"].astype(str).apply(lambda x: Path(x).stem)


    keys = [c for c in ["Fécondation", "Condition", "Réplicat", "Specimen_ID"] if c in df.columns]
    if not keys:
        keys = ["Specimen_ID"]


    if "Vue" in df.columns:
        df["Vue"] = df["Vue"].astype(str).apply(_norm_view_token)

    def pick(sub: pd.DataFrame, vue: str, col: str):
        if "Vue" not in sub.columns or col not in sub.columns:
            return None
        s = sub.loc[sub["Vue"] == vue, col].dropna()
        return s.iloc[0] if not s.empty else None

    def pick_status(sub: pd.DataFrame, vue: str):
        if "Vue" not in sub.columns or "Statut" not in sub.columns:
            return None
        s = sub.loc[sub["Vue"] == vue, "Statut"].dropna()
        return s.iloc[0] if not s.empty else None

    def pick_path(sub: pd.DataFrame, vue: str):
        if "Vue" not in sub.columns or "Chemin_Complet" not in sub.columns:
            return None
        s = sub.loc[sub["Vue"] == vue, "Chemin_Complet"].dropna()
        return s.iloc[0] if not s.empty else None

    out = []
    for _, sub in df.groupby(keys, dropna=False):
        row = {k: sub.iloc[0][k] for k in keys}


        row["Dist_Yeux_mm"] = pick(sub, "dessus", "Dist_Yeux_mm")
        row["Dist_Nez_mm"] = pick(sub, "dessus", "Dist_Nez_mm")
        row["Statut_dessus"] = pick_status(sub, "dessus")
        row["Chemin_dessus"] = pick_path(sub, "dessus")


        corps_cote = pick(sub, "cote", "Corps_mm")
        total_cote = pick(sub, "cote", "Total_Estimé_mm")
        corps_dessous = pick(sub, "dessous", "Corps_mm")
        total_dessous = pick(sub, "dessous", "Total_Estimé_mm")

        if corps_cote is not None or total_cote is not None:
            row["Corps_mm"] = corps_cote
            row["Total_Estimé_mm"] = total_cote
            row["Longueur_source"] = "cote"
        else:
            row["Corps_mm"] = corps_dessous
            row["Total_Estimé_mm"] = total_dessous
            row["Longueur_source"] = "dessous"

        row["Statut_cote"] = pick_status(sub, "cote")
        row["Statut_dessous"] = pick_status(sub, "dessous")
        row["Chemin_cote"] = pick_path(sub, "cote")
        row["Chemin_dessous"] = pick_path(sub, "dessous")


        if row.get("Dist_Yeux_mm") is not None and row.get("Total_Estimé_mm") not in (None, 0):
            try:
                row["Rapport_Composite"] = float(row["Dist_Yeux_mm"]) / float(row["Total_Estimé_mm"])
            except Exception:
                row["Rapport_Composite"] = None
        else:
            row["Rapport_Composite"] = None

        out.append(row)

    return pd.DataFrame(out)


def display_results(df_final: pd.DataFrame, dossier_output: str, mode_analyse: str):
    st.divider()
    st.header("1. Validation & Correction des Données")


    status_col = None
    for c in ["Statut", "Status", "Statut Algo", "status_eyes"]:
        if c in df_final.columns:
            status_col = c
            break

    if status_col:
        with st.expander("📊 Résumé qualité (succès / échecs)"):
            st.dataframe(df_final[status_col].value_counts().rename("count").to_frame())
    if "Statut" in df_final.columns:
        n = len(df_final)
        n_ok = int(df_final["Statut"].apply(_is_success).sum())
        n_fail = n - n_ok

        c1, c2, c3 = st.columns(3)
        c1.metric("Images analysées", n)
        c2.metric("Succès", n_ok)
        c3.metric("Échecs", n_fail)


        if "Vue" in df_final.columns:
            tmp = df_final.copy()
            tmp["Vue"] = tmp["Vue"].astype(str).apply(_norm_view_token)
            tmp["OK"] = tmp["Statut"].apply(_is_success)

            with st.expander("Détail par vue (dessus / cote / dessous)"):
                view_stats = (
                    tmp.groupby("Vue", as_index=False)
                       .agg(N=("OK", "size"), Success=("OK", "sum"))
                )
                view_stats["Fail"] = view_stats["N"] - view_stats["Success"]
                view_stats["SuccessRate"] = (view_stats["Success"] / view_stats["N"]).round(3)
                st.dataframe(view_stats, hide_index=True, use_container_width=True)



    if mode_analyse == "Têtards (Morphométrie)" and "Rapport" in df_final.columns:
        from stats import detect_outliers_zscore

        outliers = detect_outliers_zscore(df_final, "Rapport", threshold=3.0)
        if not outliers.empty:
            st.warning(f"⚠️ {len(outliers)} valeurs aberrantes détectées (Z-score > 3).")
            show_cols = [c for c in ["Condition", "Fichier", "Rapport", "Z_Score"] if c in outliers.columns]
            st.dataframe(outliers[show_cols].style.format({"Z_Score": "{:.2f}"}))
        else:
            st.success("✅ Aucune anomalie statistique majeure détectée (Z-score < 3).")

    st.info("💡 Tu peux corriger les valeurs directement dans le tableau ci-dessous.")


    df_view = df_final.copy()
    with st.expander("Filtres d'affichage"):
        if "Vue" in df_view.columns:
            df_view["Vue"] = df_view["Vue"].astype(str).apply(_norm_view_token)
            vues = sorted([v for v in df_view["Vue"].dropna().unique().tolist() if v])
            sel_vues = st.multiselect("Vue :", vues, default=vues)
            df_view = df_view[df_view["Vue"].isin(sel_vues)]

        if "Condition" in df_view.columns:
            conds = sorted(df_view["Condition"].dropna().unique().tolist())
            sel_conds = st.multiselect("Condition :", conds, default=conds)
            df_view = df_view[df_view["Condition"].isin(sel_conds)]

        if "Réplicat" in df_view.columns:
            reps = sorted(df_view["Réplicat"].dropna().unique().tolist())
            sel_reps = st.multiselect("Réplicat :", reps, default=reps)
            df_view = df_view[df_view["Réplicat"].isin(sel_reps)]

        if "Statut" in df_view.columns:
            show_success = st.checkbox("Afficher les succès", value=True)
            show_fails = st.checkbox("Afficher les échecs", value=True)
            if not (show_success and show_fails):
                mask_ok = df_view["Statut"].apply(_is_success)
                if show_success:
                    df_view = df_view[mask_ok]
                elif show_fails:
                    df_view = df_view[~mask_ok]
                else:
                    df_view = df_view.iloc[0:0]  



    join_keys = ["Fichier"]
    if "Chemin_Complet" in df_final.columns:
        join_keys.append("Chemin_Complet")  


    if "Image_Annotée" in df_final.columns:
        df_images = df_final[join_keys + ["Image_Annotée"]].copy()
        df_editable_full = df_final.drop(columns=["Image_Annotée"])
    else:
        df_images = pd.DataFrame(columns=join_keys + ["Image_Annotée"])
        df_editable_full = df_final


    if "Image_Annotée" in df_view.columns:
        df_editable_view = df_view.drop(columns=["Image_Annotée"])
    else:
        df_editable_view = df_view


    computed = [
        "Dist_Yeux_mm", "Dist_Nez_mm", "Rapport", "Rapport_EN",
        "Longueur_corps_mm", "Longueur_totale_mm",
        "Dist. Yeux (mm)", "Dist. Nez (mm)", "Ratio", "Ratio_EN",
        "Orientation", "Ori", "Ori_method", "Confidence", "Confiance",
    ]
    disabled_cols = [c for c in computed if c in df_editable_view.columns]

    df_edited_view = st.data_editor(
        df_editable_view,
        num_rows="dynamic",
        disabled=disabled_cols,
        key="editor",
    )


    df_full_idx = df_editable_full.set_index(join_keys)
    df_view_idx = df_edited_view.set_index(join_keys)
    df_full_idx.update(df_view_idx) 
    df_edited_data_full = df_full_idx.reset_index()


    df_edited = pd.merge(df_edited_data_full, df_images, on=join_keys, how="left", validate="one_to_one")



    if "Image_Annotée" in df_edited.columns and not df_edited["Image_Annotée"].isna().all():
        with st.expander("Aperçu d'une image annotée"):
            key_col = "Chemin_Complet" if "Chemin_Complet" in df_edited.columns else "Fichier"
            choices = df_edited[key_col].dropna().astype(str).unique().tolist()
            if choices:
                def _fmt(x):

                    try:
                        r = df_edited[df_edited[key_col].astype(str) == str(x)].iloc[0]
                        return f'{r.get("Vue","")} | {r.get("Condition","")} | {r.get("Réplicat","")} | {r.get("Fichier","")}'
                    except Exception:
                        return str(x)

                choice = st.selectbox("Choisir une image :", choices, key="preview_choice", format_func=_fmt)
                row = df_edited[df_edited[key_col].astype(str) == str(choice)].iloc[0]
                st.caption(f"Chemin: {row.get('Chemin_Complet','')}")
                img_val = row.get("Image_Annotée", None)
                if isinstance(img_val, str) and os.path.exists(img_val):
                    st.image(img_val, caption=choice)
                elif img_val is not None:

                    st.image(img_val, caption=choice)

    col_export_excel, col_export_pdf = st.columns(2)


    output_ready = setup_output_directory(dossier_output)

    with col_export_excel:
        if st.button("Sauvegarder Excel Final"):
            if output_ready:
                path_excel = os.path.join(dossier_output, "Resultats_Stage_Final.xlsx")

                df_raw = df_edited.drop(columns=["Image_Annotée"], errors="ignore")


                if "Chemin_Complet" in df_raw.columns:
                    df_raw = df_raw.drop_duplicates(subset=["Chemin_Complet"], keep="first")
                else:
                    df_raw = df_raw.drop_duplicates(keep="first")

                df_merged = build_merged_by_specimen(df_raw)


                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                    df_raw.to_excel(writer, index=False, sheet_name="RAW")
                    df_merged.to_excel(writer, index=False, sheet_name="MERGED_SPECIMEN")

                data = buf.getvalue()
                with open(path_excel, "wb") as f:
                    f.write(data)

                st.success(f"Sauvegardé : {path_excel}")

                st.download_button(
                    "Télécharger l'Excel",
                    data=data,
                    file_name="Resultats_Stage_Final.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
    return df_edited, col_export_pdf


def setup_output_directory(path: str) -> bool:
    """Crée le dossier de sortie s'il n'existe pas."""
    ok = ensure_dir(path)
    if not ok:
        st.error(f"Impossible de créer le dossier de sortie : {path}.")
    return ok
