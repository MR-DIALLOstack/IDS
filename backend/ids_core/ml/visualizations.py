"""
Génération des graphiques de performance.
Sauvegarde les plots en PNG dans ml/plots/ et retourne les chemins.
"""
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Mode non-interactif (pas de display)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

logger = logging.getLogger(__name__)

PALETTE = {
    "bg": "#0f172a",
    "card": "#1e293b",
    "accent": "#6366f1",
    "success": "#22c55e",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}


def _apply_dark_style(fig, ax_list):
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in ax_list:
        ax.set_facecolor(PALETTE["card"])
        ax.tick_params(colors=PALETTE["muted"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["muted"])
            spine.set_alpha(0.3)


class PlotGenerator:
    def __init__(self, plots_dir: str):
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Matrice de confusion
    # ------------------------------------------------------------------
    def confusion_matrix(self, cm: list, class_names: list, run_id: int) -> str:
        cm_array = np.array(cm)
        cm_norm = cm_array.astype(float) / cm_array.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        _apply_dark_style(fig, [ax])

        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, linewidths=0.5, linecolor="#1e293b",
            annot_kws={"size": 9, "color": PALETTE["text"]},
        )
        ax.set_xlabel("Prédit", fontsize=11)
        ax.set_ylabel("Réel", fontsize=11)
        ax.set_title(f"Matrice de confusion — Run #{run_id}", fontsize=13, pad=15)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        path = self.plots_dir / f"confusion_matrix_run{run_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Confusion matrix sauvegardée : {path}")
        return str(path)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------
    def feature_importance(self, features: list, importances: list, run_id: int, model_type: str) -> str:
        n = min(20, len(features))
        features = features[:n]
        importances = importances[:n]

        colors = [
            PALETTE["accent"] if v >= max(importances) * 0.7
            else PALETTE["warning"] if v >= max(importances) * 0.4
            else PALETTE["muted"]
            for v in importances
        ]

        fig, ax = plt.subplots(figsize=(10, 0.4 * n + 2))
        _apply_dark_style(fig, [ax])

        bars = ax.barh(features[::-1], importances[::-1], color=colors[::-1], height=0.7)
        ax.set_xlabel("Importance", fontsize=11)
        ax.set_title(f"Top {n} features — {model_type} Run #{run_id}", fontsize=13, pad=15)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

        # Annotations
        for bar, val in zip(bars, importances[::-1]):
            ax.text(
                bar.get_width() + max(importances) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left",
                color=PALETTE["muted"], fontsize=8,
            )

        plt.tight_layout()
        path = self.plots_dir / f"feature_importance_run{run_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Courbe ROC
    # ------------------------------------------------------------------
    def roc_curve_multiclass(self, y_test, y_proba, class_names: list, run_id: int) -> str:
        from sklearn.preprocessing import label_binarize
        from sklearn.metrics import roc_curve, auc

        y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        fig, ax = plt.subplots(figsize=(9, 7))
        _apply_dark_style(fig, [ax])

        cmap = plt.cm.get_cmap("tab10", len(class_names))
        for i, cls in enumerate(class_names):
            if i >= y_proba.shape[1]:
                break
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=1.5, label=f"{cls} (AUC={roc_auc:.2f})", color=cmap(i))

        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("Taux de faux positifs", fontsize=11)
        ax.set_ylabel("Taux de vrais positifs", fontsize=11)
        ax.set_title(f"Courbes ROC — Run #{run_id}", fontsize=13, pad=15)
        ax.legend(fontsize=8, facecolor=PALETTE["card"], labelcolor=PALETTE["text"])
        plt.tight_layout()

        path = self.plots_dir / f"roc_curve_run{run_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Courbe de perte autoencoder
    # ------------------------------------------------------------------
    def autoencoder_loss(self, loss: list, val_loss: list, run_id: int) -> str:
        fig, ax = plt.subplots(figsize=(9, 5))
        _apply_dark_style(fig, [ax])

        epochs = range(1, len(loss) + 1)
        ax.plot(epochs, loss, color=PALETTE["accent"], lw=2, label="Perte entraînement")
        ax.plot(epochs, val_loss, color=PALETTE["warning"], lw=2, linestyle="--", label="Perte validation")
        ax.set_xlabel("Époque", fontsize=11)
        ax.set_ylabel("MSE Loss", fontsize=11)
        ax.set_title(f"Courbe d'apprentissage — Autoencoder Run #{run_id}", fontsize=13, pad=15)
        ax.legend(fontsize=9, facecolor=PALETTE["card"], labelcolor=PALETTE["text"])
        plt.tight_layout()

        path = self.plots_dir / f"autoencoder_loss_run{run_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Comparaison des modèles (barchart)
    # ------------------------------------------------------------------
    def model_comparison(self, runs_data: list, run_id: int) -> str:
        """runs_data = [{"name": "XGBoost", "f1": 0.97, "auc": 0.99, "fpr": 0.01}, …]"""
        if not runs_data:
            return ""

        metrics = ["f1", "auc", "fpr"]
        labels = ["F1-score", "AUC-ROC", "Faux positifs"]
        n_runs = len(runs_data)
        x = np.arange(len(metrics))
        width = 0.7 / n_runs
        cmap = plt.cm.get_cmap("tab10", n_runs)

        fig, ax = plt.subplots(figsize=(10, 6))
        _apply_dark_style(fig, [ax])

        for i, run in enumerate(runs_data):
            vals = [run.get(m, 0) or 0 for m in metrics]
            offset = (i - n_runs / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width * 0.9, label=run["name"], color=cmap(i), alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylim(0, 1.1)
        ax.set_title("Comparaison des modèles", fontsize=13, pad=15)
        ax.legend(fontsize=9, facecolor=PALETTE["card"], labelcolor=PALETTE["text"])
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        plt.tight_layout()

        path = self.plots_dir / f"model_comparison_run{run_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(path)
