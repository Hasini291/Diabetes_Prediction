"""SHAP explainability helper with caching and multi-class shape handling."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


@st.cache_resource
def get_shap_explainer(model_key: str, _model):
    """Create and cache a shap.TreeExplainer for the given Random Forest model."""
    try:
        import shap  # type: ignore

        return shap.TreeExplainer(_model)
    except Exception:
        return None


def _extract_class_shap(shap_vals, expected_value, class_idx: int) -> tuple[np.ndarray, float]:
    """Normalize SHAP multi-class outputs across SHAP versions (list, 3D ndarray, 2D ndarray)."""
    if isinstance(shap_vals, list):
        contrib = np.asarray(shap_vals[class_idx][0], dtype=float)
    elif getattr(shap_vals, "ndim", 0) == 3:
        # SHAP >= 0.45 / 0.5x returns (n_samples, n_features, n_classes)
        contrib = np.asarray(shap_vals[0, :, class_idx], dtype=float)
    elif getattr(shap_vals, "ndim", 0) == 2:
        contrib = np.asarray(shap_vals[0], dtype=float)
    else:
        contrib = np.asarray(shap_vals, dtype=float).reshape(-1)

    if isinstance(expected_value, (list, np.ndarray)) and np.ndim(expected_value) > 0:
        base = float(expected_value[class_idx])
    else:
        base = float(expected_value)
    return contrib, base


def _tree_path_fallback(model, scaled_row: np.ndarray, n_features: int, class_idx: int) -> tuple[np.ndarray, float]:
    """Exact Random Forest decision-path decomposition fallback if SHAP is unavailable."""
    total_contrib = np.zeros(n_features, dtype=float)
    total_bias = 0.0
    n_trees = len(model.estimators_)
    for tree_clf in model.estimators_:
        tree = tree_clf.tree_
        ind = tree_clf.decision_path(scaled_row)
        nodes = ind.indices[ind.indptr[0]:ind.indptr[1]]
        values = tree.value[:, 0, :]
        sums = values.sum(axis=1, keepdims=True)
        probs = np.divide(values, sums, out=np.zeros_like(values, dtype=float), where=sums != 0)
        total_bias += float(probs[0, class_idx])
        for i in range(len(nodes) - 1):
            parent, child = nodes[i], nodes[i + 1]
            feat_idx = int(tree.feature[parent])
            if feat_idx >= 0:
                total_contrib[feat_idx] += float(probs[child, class_idx] - probs[parent, class_idx])
    return total_contrib / n_trees, total_bias / n_trees


def compute_explanation(
    model_key: str,
    model,
    scaled_row: np.ndarray,
    feature_names: list[str],
    class_idx: int,
    display_values: dict | None = None,
) -> dict:
    """Compute per-feature SHAP contributions (or tree-path fallback) for one prediction."""
    explainer = get_shap_explainer(model_key, model)
    explanation_obj = None
    method = "SHAP TreeExplainer"

    if explainer is not None:
        try:
            shap_vals = explainer.shap_values(scaled_row)
            contrib, base = _extract_class_shap(shap_vals, explainer.expected_value, class_idx)
            import shap  # type: ignore

            data_vals = np.array(
                [display_values[f] if display_values and f in display_values else scaled_row[0, i]
                 for i, f in enumerate(feature_names)],
                dtype=float,
            )
            explanation_obj = shap.Explanation(
                values=contrib * 100.0,
                base_values=base * 100.0,
                data=data_vals,
                feature_names=feature_names,
            )
        except Exception:
            contrib, base = _tree_path_fallback(model, scaled_row, len(feature_names), class_idx)
            method = "Random Forest Tree-Path Decomposition (fallback)"
    else:
        contrib, base = _tree_path_fallback(model, scaled_row, len(feature_names), class_idx)
        method = "Random Forest Tree-Path Decomposition (fallback)"

    return {
        "contributions": contrib,
        "base_value": base,
        "method": method,
        "shap_explanation": explanation_obj,
    }


def top_features_sentence(
    feature_names: list[str], contributions: np.ndarray, predicted_label: str, top_n: int = 3
) -> str:
    """Build a concise plain-language sentence naming the top 3 contributing features."""
    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    parts = []
    for idx in order:
        feat = feature_names[int(idx)]
        pp = float(contributions[int(idx)]) * 100.0
        direction = "increased" if pp >= 0 else "decreased"
        parts.append(f"**{feat}** ({direction} by {abs(pp):.1f} pp)")
    if not parts:
        return f"No single input strongly shifted the prediction for **{predicted_label}**."
    return f"Top factors for **{predicted_label}**: " + ", ".join(parts) + "."


def create_shap_waterfall_figure(shap_explanation, predicted_label: str):
    """Render a compact SHAP waterfall plot for the predicted class (in percentage points)."""
    import shap  # type: ignore

    plt.close("all")
    fig = plt.figure(figsize=(7.6, 4.2))
    shap.plots.waterfall(shap_explanation, max_display=8, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.6, 4.2)
    plt.title(
        f"SHAP Waterfall — {predicted_label} Probability (pp)",
        fontsize=10.5,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    return fig


def create_contribution_bar_figure(
    feature_names: list[str], contributions: np.ndarray, predicted_label: str, method: str
):
    """Fallback / bar chart of feature contributions in percentage points."""
    order = np.argsort(np.abs(contributions))[::-1][:8][::-1]
    feats = [feature_names[i] for i in order]
    vals = [float(contributions[i]) * 100.0 for i in order]
    colors = ["#0F766E" if v >= 0 else "#E11D48" for v in vals]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.barh(feats, vals, color=colors, height=0.62)
    ax.axvline(0, color="#64748B", linewidth=1.0, linestyle="--")
    ax.set_xlabel(f"Contribution to {predicted_label} probability (pp)", fontsize=9)
    ax.set_title(f"Feature Drivers ({method})", fontsize=10.5, fontweight="bold", pad=8)
    ax.tick_params(colors="#475569", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig
