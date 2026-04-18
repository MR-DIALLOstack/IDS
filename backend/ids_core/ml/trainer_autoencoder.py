"""
Autoencoder pour la détection d'anomalies non supervisée.
Entraîné uniquement sur le trafic BENIGN — toute erreur élevée = anomalie.
"""
import logging
import numpy as np
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


class AutoencoderTrainer:
    """
    Autoencoder Keras entraîné sur le trafic normal (BENIGN).
    L'erreur de reconstruction sert de score d'anomalie.

    Exemple :
        trainer = AutoencoderTrainer(input_dim=60, models_dir="backend/ml/models_saved")
        results = trainer.train(X_train_benign, X_test, y_test, class_names)
    """

    def __init__(self, input_dim: int, models_dir: str, threshold_percentile: int = 95):
        self.input_dim = input_dim
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.threshold_percentile = threshold_percentile
        self.threshold = None
        self.model = None
        self._build_model()

    def _build_model(self):
        """Architecture : encodeur compressant jusqu'à input_dim//4, puis décodeur symétrique."""
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, Model

            bottleneck = max(self.input_dim // 4, 8)
            mid = self.input_dim // 2

            inp = layers.Input(shape=(self.input_dim,))
            # Encodeur
            x = layers.Dense(mid, activation="relu")(inp)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(bottleneck, activation="relu")(x)
            encoded = layers.BatchNormalization()(x)
            # Décodeur
            x = layers.Dense(mid, activation="relu")(encoded)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            decoded = layers.Dense(self.input_dim, activation="linear")(x)

            self.model = Model(inp, decoded, name="autoencoder")
            self.model.compile(optimizer="adam", loss="mse")
            logger.info(
                f"Autoencoder construit : {self.input_dim} → {mid} → {bottleneck} → {mid} → {self.input_dim}"
            )
        except ImportError:
            logger.warning("TensorFlow non disponible. Utilisation d'un fallback sklearn.")
            self.model = None

    def train(
        self,
        X_train_benign: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_names: list,
        epochs: int = 30,
        batch_size: int = 512,
    ) -> dict:
        import time
        t0 = time.time()

        if self.model is None:
            return self._train_fallback(X_train_benign, X_test, y_test, class_names)

        logger.info(f"Entraînement autoencoder sur {len(X_train_benign):,} flux BENIGN…")

        history = self.model.fit(
            X_train_benign, X_train_benign,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=self._get_callbacks(),
            verbose=0,
        )

        training_time = time.time() - t0

        # Calcul du seuil sur les données d'entraînement
        recon_errors_train = self._reconstruction_error(X_train_benign)
        self.threshold = float(np.percentile(recon_errors_train, self.threshold_percentile))
        logger.info(f"Seuil d'anomalie (percentile {self.threshold_percentile}) : {self.threshold:.6f}")

        # Évaluation sur le jeu de test
        recon_errors_test = self._reconstruction_error(X_test)
        y_pred_binary = (recon_errors_test > self.threshold).astype(int)

        # Convertir y_test en binaire (0=BENIGN, 1=attaque)
        try:
            benign_idx = class_names.index("BENIGN")
            y_test_binary = (y_test != benign_idx).astype(int)
        except ValueError:
            y_test_binary = y_test

        from sklearn.metrics import (
            classification_report, confusion_matrix,
            roc_auc_score, accuracy_score,
        )

        acc = accuracy_score(y_test_binary, y_pred_binary)
        cm = confusion_matrix(y_test_binary, y_pred_binary).tolist()

        try:
            auc = roc_auc_score(y_test_binary, recon_errors_test)
        except Exception:
            auc = None

        report = classification_report(
            y_test_binary, y_pred_binary,
            target_names=["BENIGN", "ATTACK"],
            output_dict=True,
            zero_division=0,
        )

        return {
            "model_type": "autoencoder",
            "accuracy": float(acc),
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"],
            "auc_roc": float(auc) if auc else None,
            "threshold": self.threshold,
            "per_class_report": report,
            "confusion_matrix": cm,
            "class_names": ["BENIGN", "ATTACK"],
            "training_time_seconds": training_time,
            "n_train_samples": len(X_train_benign),
            "n_test_samples": len(X_test),
            "n_features": self.input_dim,
            "loss_history": history.history.get("loss", []),
            "val_loss_history": history.history.get("val_loss", []),
        }

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        X_reconstructed = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - X_reconstructed), axis=1)

    def _get_callbacks(self):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        return [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        ]

    def _train_fallback(self, X_train, X_test, y_test, class_names):
        """Fallback : Isolation Forest si TF absent."""
        logger.info("Fallback : entraînement Isolation Forest…")
        from sklearn.ensemble import IsolationForest
        import time
        t0 = time.time()
        self.model = IsolationForest(n_estimators=200, contamination=0.1, random_state=42, n_jobs=-1)
        self.model.fit(X_train)
        scores = -self.model.score_samples(X_test)
        self.threshold = float(np.percentile(scores, self.threshold_percentile))
        training_time = time.time() - t0
        return {
            "model_type": "isolation_forest_fallback",
            "training_time_seconds": training_time,
            "threshold": self.threshold,
            "n_train_samples": len(X_train),
            "n_features": X_train.shape[1],
        }

    def predict_anomaly(self, X: np.ndarray) -> dict:
        """Prédit si un flux est normal ou anormal."""
        if self.threshold is None:
            raise RuntimeError("Le modèle n'a pas encore été entraîné.")
        errors = self._reconstruction_error(X)
        is_anomaly = errors > self.threshold
        return {
            "reconstruction_errors": errors.tolist(),
            "is_anomaly": is_anomaly.tolist(),
            "anomaly_scores": (errors / self.threshold).tolist(),
        }

    def save(self, run_id: int) -> str:
        path = self.models_dir / f"autoencoder_run{run_id}.h5"
        if hasattr(self.model, "save"):
            self.model.save(str(path))
        else:
            joblib.dump(self.model, str(path).replace(".h5", ".pkl"))
        joblib.dump(self.threshold, self.models_dir / f"autoencoder_threshold_run{run_id}.pkl")
        logger.info(f"Autoencoder sauvegardé : {path}")
        return str(path)
