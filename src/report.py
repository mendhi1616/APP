from fpdf import FPDF
import pandas as pd
import os
from datetime import datetime

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Rapport Morphométrie Xenopus', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(df_results: pd.DataFrame, df_stats: pd.DataFrame, output_path: str):
    """
    Generate a PDF report.
    df_results should be the filtered dataframe used for analysis (e.g. only profile_ok).
    """
    pdf = PDFReport()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(0, 10, f"Date du rapport: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "1. Résumé des Données (Filtres appliqués)", ln=True)
    pdf.set_font("Arial", size=11)

    total_images = len(df_results)
    if "Statut" in df_results.columns:
        status_counts = df_results["Statut"].fillna("NA").value_counts().to_dict()
        pdf.ln(2)
        pdf.cell(0, 8, "Répartition des statuts:", ln=True)
        for k, v in status_counts.items():
            pdf.cell(0, 7, f"- {k}: {v}", ln=True)

    conditions = df_results['Condition'].unique() if not df_results.empty else []

    pdf.cell(0, 8, f"Nombre total d'images incluses: {total_images}", ln=True)
    pdf.cell(0, 8, f"Conditions détectées: {', '.join(conditions)}", ln=True)


    if 'Orientation' in df_results.columns:
         pdf.ln(2)
         pdf.cell(0, 8, "Note: Les données sont filtrées (yeux détectés et mesures valides).", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "2. Analyse Statistique (vs Témoin)", ln=True)

    def _get(row, *keys, default=""):
        for k in keys:
            if k in row.index:
                v = row[k]
                return "" if (v is None) else str(v)
        return default

    if df_stats is not None and (not df_stats.empty):
        pdf.set_font("Arial", 'B', 10)
        col_widths = [55, 28, 28, 28, 18, 28]  # total ~185, plus stable
        headers = ["Comparaison", "Med. Temoin", "Med. Cond.", "P (Holm)", "Sig.", "Effet"]

        for w, h in zip(col_widths, headers):
            pdf.cell(w, 8, h, 1)
        pdf.ln()


        pdf.set_font("Arial", size=10)
        for _, row in df_stats.iterrows():
            comp = _get(row, "Comparaison", "Comparison", "Test", "Comparaison (Témoin vs Cond.)")
            med_t = _get(row, "median_control", "Median_Control", "Médiane Témoin", "Mediane Temoin", "Median Témoin", "Median Temoin")
            med_c = _get(row, "median_condition", "Median_Cond", "Médiane Cond.", "Mediane Cond.", "Median Cond.", "Median Condition")

            pval_holm = _get(row, "p_value_holm_str", "p_value_holm", "P-value Holm", default="")
            pval_raw  = _get(row, "p_value_str", "P-value (str)", "P-value", "p_value", "p", "Pvalue")

            pval = pval_holm if pval_holm != "" else pval_raw


            signif = _get(row, "signif", "Signif.", "Significance", "Significatif", "Sig", default="")
            if signif == "":
                try:
                    p = float(str(pval).replace(",", "."))
                    signif = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
                except Exception:
                    signif = ""

            effect = _get(row, "effect", "Effect", "Taille d'effet", default="")


            cells = [comp, med_t, med_c, pval, signif, effect]
            for w, val in zip(col_widths, cells):
                pdf.cell(w, 8, str(val)[:40], 1)  # coupe safe si très long
            pdf.ln(8)

    else:
        pdf.set_font("Arial", 'I', 11)
        pdf.cell(0, 10, "Aucune statistique calculée (df_stats vide ou pas de témoin).", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "3. Moyennes par Condition", ln=True)
    if not df_results.empty:

        measure_cols = [c for c in ["Corps_mm", "Dist_Yeux_mm", "Rapport", "Dist_Nez_mm", "Rapport_EN"] if c in df_results.columns]
        summary = df_results.groupby("Condition")[measure_cols].mean().reset_index()

        pdf.set_font("Arial", 'B', 10)
        headers = ["Condition"]
        if "Corps_mm" in measure_cols: headers.append("Corps (mm)")
        if "Dist_Yeux_mm" in measure_cols: headers.append("Yeux (mm)")
        if "Dist_Nez_mm" in measure_cols: headers.append("Nez (mm)")
        if "Rapport" in measure_cols: headers.append("Rapport")
        if "Rapport_EN" in measure_cols: headers.append("Rapport EN")


        col_width = 30

        for w, h in zip(col_widths, headers):
            pdf.cell(w, 8, h, 1)
        pdf.ln()


        pdf.set_font("Arial", size=10)
        for _, row in summary.iterrows():
            pdf.cell(col_width, 8, str(row["Condition"]), 1)
            if "Corps_mm" in measure_cols: pdf.cell(col_width, 8, f"{row['Corps_mm']:.3f}", 1)
            if "Dist_Yeux_mm" in measure_cols: pdf.cell(col_width, 8, f"{row['Dist_Yeux_mm']:.3f}", 1)
            if "Dist_Nez_mm" in measure_cols: pdf.cell(col_width, 8, f"{row['Dist_Nez_mm']:.3f}", 1)
            if "Rapport" in measure_cols: pdf.cell(col_width, 8, f"{row['Rapport']:.4f}", 1)
            if "Rapport_EN" in measure_cols: pdf.cell(col_width, 8, f"{row['Rapport_EN']:.4f}", 1)
            pdf.ln()


    try:
        pdf.output(output_path)
        return True
    except Exception as e:
        print(f"Erreur PDF: {e}")
        return False
