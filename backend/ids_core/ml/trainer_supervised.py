"""
Entraînement des modèles supervisés — XGBoost, Random Forest, MLP
"""
import time
import logging
import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score,
)
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


class SupervisedTrainer:
    """
    Entraîne un modèle supervisé et calcule ses métriques.

    Exemple :
        trainer = SupervisedTrainer("xgboost", models_dir="backend/ml/models_saved")
        results = trainer.train(X_train, X_test, y_train, y_test, class_names)
    """

    MODELS = {
        "xgboost": lambda: XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "mlp": lambda: MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=512,
            learning_rate_init=0.001,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
    }

    def __init__(self, model_type: str, models_dir: str):
        if model_type not in self.MODELS:
            raise ValueError(f"Modèle inconnu : {model_type}. Choisir parmi {list(self.MODELS)}")
        self.model_type = model_type
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model = self.MODELS[model_type]()

    def train(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        class_names: list,
    ) -> dict:
        """Entraîne et évalue le modèle. Retourne un dict de métriques."""
        logger.info(f"Entraînement {self.model_type}…")
        t0 = time.time()

        self.model.fit(X_train, y_train)
        training_time = time.time() - t0
        logger.info(f"Entraînement terminé en {training_time:.1f}s")

        # Prédictions
        y_pred = self.model.predict(X_test)
        y_proba = self._get_probabilities(X_test)

        # Métriques
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred).tolist()

        # AUC-ROC multiclasses (OVR)
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        except Exception:
            auc = None

        # Taux de faux positifs global
        fpr = self._global_fpr(y_test, y_pred, class_names)

        results = {
            "model_type": self.model_type,
            "accuracy": float(acc),
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"],
            "auc_roc": float(auc) if auc is not None else None,
            "false_positive_rate": fpr,
            "per_class_report": report,
            "confusion_matrix": cm,
            "class_names": class_names,
            "training_time_seconds": training_time,
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
            "n_features": X_train.shape[1],
        }

        logger.info(
            f"Résultats {self.model_type} → "
            f"Acc={acc:.4f} | F1={results['f1_macro']:.4f} | AUC={auc:.4f if auc else 'N/A'}"
        )
        return results

    def _get_probabilities(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        return np.zeros((len(X), 1))

    def _global_fpr(self, y_true, y_pred, class_names: list) -> float:
        """FPR global : proportion de BENIGN classé comme attaque."""
        try:
            benign_idx = class_names.index("BENIGN")
            benign_mask = y_true == benign_idx
            fp = np.sum((y_pred != benign_idx) & benign_mask)
            tn = np.sum((y_pred == benign_idx) & benign_mask)
            return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        except ValueError:
            return 0.0

    def get_feature_importances(self, feature_names: list) -> dict:
        """Retourne les importances de features triées."""
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            sorted_idx = np.argsort(importances)[::-1]
            return {
                "features": [feature_names[i] for i in sorted_idx[:20]],
                "importances": importances[sorted_idx[:20]].tolist(),
            }
        return {}

    def save(self, run_id: int) -> str:
        """Sauvegarde le modèle et retourne son chemin."""
        path = self.models_dir / f"{self.model_type}_run{run_id}.pkl"
        joblib.dump(self.model, path)
        logger.info(f"Modèle sauvegardé : {path}")
        return str(path)

    @classmethod
    def load(cls, model_path: str, model_type: str, models_dir: str):
        trainer = cls.__new__(cls)
        trainer.model_type = model_type
        trainer.models_dir = Path(models_dir)
        trainer.model = joblib.load(model_path)
        return trainer
