"""
Vues API REST — IDS Hybride
"""
import threading
import logging
from pathlib import Path
from django.conf import settings
from django.http import FileResponse, Http404
from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.permissions import AllowAny

from ids_core.models import TrainingRun, Prediction
from ids_core.services import TrainingService
from .serializers import (
    TrainingRunSerializer, TrainRequestSerializer,
    PredictionSerializer, PredictRequestSerializer,
)

logger = logging.getLogger(__name__)


class TrainingRunViewSet(viewsets.ReadOnlyModelViewSet):
    """
    GET  /api/runs/          → Liste des sessions d'entraînement
    GET  /api/runs/{id}/     → Détail d'une session
    POST /api/runs/train/    → Lancer un entraînement
    GET  /api/runs/{id}/plot/{plot_type}/ → Récupérer un graphique PNG
    """
    queryset = TrainingRun.objects.select_related("metrics").all()
    serializer_class = TrainingRunSerializer

    @action(detail=False, methods=["post"], url_path="train",
            permission_classes=[AllowAny])
    def train(self, request):
        """Lance un entraînement ML (asynchrone via thread)."""
        serializer = TrainRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        params = serializer.validated_data

        # Lancement asynchrone pour ne pas bloquer la requête HTTP
        def _run():
            service = TrainingService()
            service.run_training(
                model_type=params["model_type"],
                apply_smote=params["apply_smote"],
                test_size=params["test_size"],
            )

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        # Créer immédiatement un run "pending" pour avoir un ID à retourner
        run = TrainingRun.objects.create(
            model_type=params["model_type"],
            status="pending",
            parameters=params,
        )
        return Response(
            {"message": "Entraînement lancé.", "run_id": run.id},
            status=status.HTTP_202_ACCEPTED,
        )

    @action(detail=True, methods=["get"], url_path=r"plot/(?P<plot_type>[a-z_]+)")
    def plot(self, request, pk=None, plot_type=None):
        """Retourne un plot PNG associé au run."""
        run = self.get_object()
        plot_map = {
            "confusion": run.plot_confusion_path,
            "roc": run.plot_roc_path,
            "shap": run.plot_shap_path,
            "feature_importance": run.plot_feature_importance_path,
        }
        path = plot_map.get(plot_type, "")
        if not path or not Path(path).exists():
            raise Http404("Graphique non disponible")
        return FileResponse(open(path, "rb"), content_type="image/png")

    @action(detail=False, methods=["get"], url_path="stats")
    def stats(self, request):
        """Statistiques globales pour le dashboard."""
        from django.db.models import Avg, Max
        from ids_core.models import ModelMetrics

        total_runs = TrainingRun.objects.count()
        completed = TrainingRun.objects.filter(status="completed").count()
        best = (
            ModelMetrics.objects
            .select_related("training_run")
            .order_by("-f1_macro")
            .first()
        )
        avg_f1 = ModelMetrics.objects.aggregate(avg=Avg("f1_macro"))["avg"]

        return Response({
            "total_runs": total_runs,
            "completed_runs": completed,
            "best_f1": best.f1_macro if best else None,
            "best_model": best.training_run.get_model_type_display() if best else None,
            "average_f1": round(avg_f1, 4) if avg_f1 else None,
            "total_predictions": Prediction.objects.count(),
            "total_alerts": Prediction.objects.filter(is_alert=True).count(),
        })


class PredictionViewSet(viewsets.ReadOnlyModelViewSet):
    """
    GET  /api/predictions/        → Liste des prédictions
    POST /api/predictions/predict/ → Prédire un flux réseau
    """
    queryset = Prediction.objects.all()
    serializer_class = PredictionSerializer

    @action(detail=False, methods=["post"], permission_classes=[AllowAny])
    def predict(self, request):
        """Prédit le verdict d'un flux réseau à partir de ses features."""
        serializer = PredictRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        features = serializer.validated_data["features"]
        run_id = serializer.validated_data.get("run_id")

        try:
            run = (
                TrainingRun.objects.filter(pk=run_id, status="completed").first()
                if run_id
                else TrainingRun.objects.filter(status="completed").order_by("-completed_at").first()
            )
            if not run:
                return Response(
                    {"error": "Aucun modèle entraîné disponible."},
                    status=status.HTTP_404_NOT_FOUND,
                )

            import joblib
            import numpy as np
            from pathlib import Path

            model = joblib.load(run.model_path)
            proc_dir = settings.BASE_DIR.parent / "data" / "processed"
            scaler = joblib.load(proc_dir / "scaler.pkl")
            le = joblib.load(proc_dir / "label_encoder.pkl")
            selected = joblib.load(proc_dir / "selected_features.pkl")

            # Construire le vecteur de features
            vec = np.array([[features.get(f, 0.0) for f in selected]])
            vec_scaled = scaler.transform(vec)

            proba = model.predict_proba(vec_scaled)[0]
            pred_idx = int(np.argmax(proba))
            verdict = le.inverse_transform([pred_idx])[0]
            confidence = float(proba[pred_idx])
            raw_proba = {le.classes_[i]: float(proba[i]) for i in range(len(proba))}

            prediction = Prediction.objects.create(
                training_run=run,
                input_features=features,
                verdict=verdict,
                confidence_score=confidence,
                raw_probabilities=raw_proba,
                is_alert=(verdict != "BENIGN" and confidence > 0.7),
            )
            return Response(PredictionSerializer(prediction).data, status=status.HTTP_201_CREATED)

        except Exception as exc:
            logger.exception("Erreur lors de la prédiction")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
