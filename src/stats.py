import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional, Dict, List


def calculate_significant_stats(
    df: pd.DataFrame,
    measure_col: str,
    control_group: str = "Témoin",
) -> pd.DataFrame:
    """
    Compare chaque Condition au groupe contrôle.
    - Si normalité OK -> t-test (Welch si variances ≠)
    - Sinon -> Mann-Whitney
    Retourne aussi un effet (Cohen d ou rank-biserial) + p ajustée (Holm).
    """
    if df is None or df.empty:
        return pd.DataFrame()

    if "Condition" not in df.columns or measure_col not in df.columns:
        return pd.DataFrame()

    if control_group not in df["Condition"].dropna().unique():
        return pd.DataFrame()

    def _is_normal(x: np.ndarray) -> bool:
        x = x[~np.isnan(x)]
        if len(x) < 3:
            return False

        if len(x) > 5000:
            return True
        try:
            return stats.shapiro(x).pvalue > 0.05
        except Exception:
            return False

    def _cohen_d(a, b):
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if len(a) < 2 or len(b) < 2:
            return np.nan
        va = np.var(a, ddof=1)
        vb = np.var(b, ddof=1)
        sp = np.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2))
        if sp == 0:
            return np.nan
        return (np.mean(b) - np.mean(a)) / sp  # effet = (condition - contrôle)

    def _rank_biserial(u_stat, n1, n2):

        if n1 <= 0 or n2 <= 0:
            return np.nan
        return 1.0 - (2.0 * u_stat) / (n1 * n2)

    ctrl = df[df["Condition"] == control_group][measure_col].astype(float).to_numpy()
    ctrl = ctrl[~np.isnan(ctrl)]

    rows = []
    conditions = [c for c in df["Condition"].dropna().unique() if c != control_group]

    for cond in conditions:
        x = df[df["Condition"] == cond][measure_col].astype(float).to_numpy()
        x = x[~np.isnan(x)]

        def _iqr(a: np.ndarray) -> float:
            a = a[~np.isnan(a)]
            if len(a) < 2:
                return np.nan
            q1 = np.percentile(a, 25)
            q3 = np.percentile(a, 75)
            return float(q3 - q1)

        row = {
            "Measure": measure_col,
            "Control": control_group,
            "Condition": cond,

            "n_control": int(len(ctrl)),
            "n_condition": int(len(x)),

            "mean_control": float(np.mean(ctrl)) if len(ctrl) else np.nan,
            "mean_condition": float(np.mean(x)) if len(x) else np.nan,
            "std_control": float(np.std(ctrl, ddof=1)) if len(ctrl) > 1 else np.nan,
            "std_condition": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,


            "median_control": float(np.median(ctrl)) if len(ctrl) else np.nan,
            "median_condition": float(np.median(x)) if len(x) else np.nan,
            "iqr_control": _iqr(ctrl),
            "iqr_condition": _iqr(x),

            "test": None,
            "p_value": np.nan,
            "p_value_holm": np.nan,
            "effect": np.nan,


            "p_value_str": "",
            "p_value_holm_str": "",
            "signif": "",
        }


        if len(ctrl) < 2 or len(x) < 2:
            row["test"] = "insufficient_n"
            rows.append(row)
            continue

        normal_ctrl = _is_normal(ctrl)
        normal_x = _is_normal(x)

        if normal_ctrl and normal_x:

            try:
                p_lev = stats.levene(ctrl, x).pvalue
            except Exception:
                p_lev = 0.0
            equal_var = bool(p_lev > 0.05)

            t = stats.ttest_ind(ctrl, x, equal_var=equal_var, nan_policy="omit")
            row["test"] = "t_test" if equal_var else "welch_t"
            row["p_value"] = float(t.pvalue)
            row["effect"] = float(_cohen_d(ctrl, x))
        else:
            u = stats.mannwhitneyu(ctrl, x, alternative="two-sided")
            row["test"] = "mann_whitney"
            row["p_value"] = float(u.pvalue)
            row["effect"] = float(_rank_biserial(u.statistic, len(ctrl), len(x)))

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out


    valid = out["p_value"].notna()
    pvals = out.loc[valid, "p_value"].to_numpy()

    if len(pvals) > 0:
        order = np.argsort(pvals)
        adj = np.empty_like(pvals)
        m = len(pvals)
        for k, idx in enumerate(order):
            adj[idx] = min(1.0, (m - k) * pvals[idx])

        for i in range(1, m):
            adj[order[i]] = max(adj[order[i]], adj[order[i-1]])
        out.loc[valid, "p_value_holm"] = adj
    else:
        out["p_value_holm"] = np.nan

    def _stars(p: float) -> str:
        if not (p == p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"


    if "p_value" in out.columns:
        out["p_value_str"] = out["p_value"].apply(lambda v: "" if not (v == v) else f"{v:.3g}")
    if "p_value_holm" in out.columns:
        out["p_value_holm_str"] = out["p_value_holm"].apply(lambda v: "" if not (v == v) else f"{v:.3g}")
        out["signif"] = out["p_value_holm"].apply(_stars)

    return out.sort_values("p_value_holm", na_position="last")


def detect_outliers_zscore(df: pd.DataFrame, column: str, threshold: float = 3.0) -> pd.DataFrame:
    if df.empty or column not in df.columns:
        return pd.DataFrame()

    try:
        z_scores = df.groupby("Condition")[column].transform(lambda x: stats.zscore(x, nan_policy='omit'))
        df_out = df.copy()
        df_out['Z_Score'] = z_scores
        outliers = df_out[np.abs(df_out['Z_Score']) > threshold].copy()
        outliers = outliers.sort_values(by='Z_Score', key=abs, ascending=False)

        return outliers
    except Exception as e:
        print(f"Error calculating outliers: {e}")
        return pd.DataFrame()
