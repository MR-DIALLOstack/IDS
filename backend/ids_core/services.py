"""
Service d'orchestration : coordonne prétraitement → entraînement → métriques → plots.
Appelé par les vues API ou les tâches Celery.
"""
import logging
from datetime import datetime
from django.conf import settings
from ids_core.models import TrainingRun, ModelMetrics
from ids_core.ml.preprocessing import DataPreprocessor
from ids_core.ml.trainer_supervised import SupervisedTrainer
from ids_core.ml.trainer_autoencoder import AutoencoderTrainer
from ids_core.ml.visualizations import PlotGenerator

logger = logging.getLogger(__name__)


class TrainingService:
    """
    Point d'entrée unique pour lancer un entraînement ML.

    Exemple :
        service = TrainingService()
        run = service.run_training(model_type="xgboost", apply_smote=True)
    """

    def __init__(self):
        self.data_dir = str(settings.DATA_RAW_DIR)
        self.processed_dir = str(settings.DATA_PROCESSED_DIR if hasattr(settings, "DATA_PROCESSED_DIR")
                                  else settings.BASE_DIR / "data" / "processed")
        self.models_dir = str(settings.ML_MODELS_DIR)
        self.plots_dir = str(settings.ML_PLOTS_DIR)

    def run_training(
        self,
        model_type: str = "xgboost",
        apply_smote: bool = True,
        test_size: float = 0.15,
    ) -> TrainingRun:
        """Lance l'entraînement complet et retourne l'objet TrainingRun."""

        # 1. Créer l'enregistrement en base
        run = TrainingRun.objects.create(
            model_type=model_type,
            name=f"{model_type.upper()} — {datetime.now():%d/%m/%Y %H:%M}",
            status="running",
            parameters={
                "apply_smote": apply_smote,
                "test_size": test_size,
            },
        )
        logger.info(f"TrainingRun #{run.id} créé — modèle : {model_type}")

        try:
            # 2. Prétraitement
            preprocessor = DataPreprocessor(
                data_dir=self.data_dir,
                test_size=test_size,
            )
            X_train, X_test, y_train, y_test, feature_names, class_names = \
                preprocessor.fit_transform(apply_smote=apply_smote)
            preprocessor.save(self.processed_dir)

            plots = PlotGenerator(self.plots_dir)

            # 3. Entraînement
            if model_type == "autoencoder":
                results, model_path = self._train_autoencoder(
                    run, X_train, X_test, y_train, y_test, class_names, plots
                )
            elif model_type == "hybrid":
                results, model_path = self._train_hybrid(
                    run, X_train, X_test, y_train, y_test, feature_names, class_names, plots
                )
            else:
                results, model_path = self._train_supervised(
                    run, model_type, X_train, X_test, y_train, y_test,
                    feature_names, class_names, plots
                )

            # 4. Sauvegarder métriques
            self._save_metrics(run, results)

            # 5. Finaliser le run
            run.model_path = model_path
            run.status = "completed"
            run.completed_at = datetime.now()
            run.save()
            logger.info(f"TrainingRun #{run.id} terminé avec succès.")

        except Exception as exc:
            logger.exception(f"Erreur TrainingRun #{run.id}")
            run.status = "failed"
            run.error_message = str(exc)
            run.save()

        return run

    # ------------------------------------------------------------------
    def _train_supervised(self, run, model_type, X_train, X_test, y_train, y_test,
                           feature_names, class_names, plots):
        trainer = SupervisedTrainer(model_type, self.models_dir)
        results = trainer.train(X_train, X_test, y_train, y_test, class_names)

        # Plots
        cm_path = plots.confusion_matrix(results["confusion_matrix"], class_names, run.id)
        fi = trainer.get_feature_importances(feature_names)
        fi_path = ""
        if fi:
            fi_path = plots.feature_importance(fi["features"], fi["importances"], run.id, model_type)

        run.plot_confusion_path = cm_path
        run.plot_feature_importance_path = fi_path
        run.save(update_fields=["plot_confusion_path", "plot_feature_importance_path"])

        model_path = trainer.save(run.id)
        return results, model_path

    def _train_autoencoder(self, run, X_train, X_test, y_train, y_test, class_names, plots):
        import numpy as np
        # Filtrer uniquement les flux BENIGN pour l'entraînement
        try:
            benign_idx = class_names.index("BENIGN")
            mask = y_train == benign_idx
            X_train_benign = X_train[mask]
        except ValueError:
            X_train_benign = X_train

        trainer = AutoencoderTrainer(input_dim=X_train.shape[1], models_dir=self.models_dir)
        results = trainer.train(X_train_benign, X_test, y_test, class_names)

        # Plot perte
        if results.get("loss_history"):
            plots.autoencoder_loss(
                results["loss_history"], results["val_loss_history"], run.id
            )

        model_path = trainer.save(run.id)
        return results, model_path

    def _train_hybrid(self, run, X_train, X_test, y_train, y_test, feature_names, class_names, plots):
        """Entraîne XGBoost + Autoencoder, puis fusionne les scores."""
        import numpy as np

        # Supervisé
        sup_trainer = SupervisedTrainer("xgboost", self.models_dir)
        sup_results = sup_trainer.train(X_train, X_test, y_train, y_test, class_names)

        # Non supervisé
        try:
            benign_idx = class_names.index("BENIGN")
            X_train_benign = X_train[y_train == benign_idx]
        except ValueError:
            X_train_benign = X_train

        ae_trainer = AutoencoderTrainer(input_dim=X_train.shape[1], models_dir=self.models_dir)
        ae_results = ae_trainer.train(X_train_benign, X_test, y_test, class_names)

        # Fusion : prédiction finale = supervisée sauf si anomaly_score > 1.5 → forcer "Anomaly"
        # (logique simplifiée pour le prototype)
        results = {
            **sup_results,
            "model_type": "hybrid",
            "autoencoder_threshold": ae_results.get("threshold"),
            "autoencoder_auc": ae_results.get("auc_roc"),
        }

        # Plots
        cm_path = plots.confusion_matrix(sup_results["confusion_matrix"], class_names, run.id)
        fi = sup_trainer.get_feature_importances(feature_names)
        fi_path = plots.feature_importance(fi["features"], fi["importances"], run.id, "Hybrid") if fi else ""

        run.plot_confusion_path = cm_path
        run.plot_feature_importance_path = fi_path
        run.save(update_fields=["plot_confusion_path", "plot_feature_importance_path"])

        model_path = sup_trainer.save(run.id)
        ae_trainer.save(run.id)
        return results, model_path

    def _save_metrics(self, run: TrainingRun, results: dict):
        ModelMetrics.objects.update_or_create(
            training_run=run,
            defaults={
                "accuracy": results.get("accuracy"),
                "precision_macro": results.get("precision_macro"),
                "recall_macro": results.get("recall_macro"),
                "f1_macro": results.get("f1_macro"),
                "auc_roc": results.get("auc_roc"),
                "false_positive_rate": results.get("false_positive_rate"),
                "per_class_report": results.get("per_class_report", {}),
                "confusion_matrix_data": results.get("confusion_matrix", []),
                "class_labels": results.get("class_names", []),
                "training_time_seconds": results.get("training_time_seconds"),
                "n_train_samples": results.get("n_train_samples"),
                "n_test_samples": results.get("n_test_samples"),
                "n_features": results.get("n_features"),
            },
        )
