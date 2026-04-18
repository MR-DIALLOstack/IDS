from rest_framework import serializers
from ids_core.models import TrainingRun, ModelMetrics, Prediction


class ModelMetricsSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelMetrics
        fields = [
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "auc_roc", "false_positive_rate", "per_class_report",
            "confusion_matrix_data", "class_labels",
            "training_time_seconds", "n_train_samples", "n_test_samples", "n_features",
        ]


class TrainingRunSerializer(serializers.ModelSerializer):
    metrics = ModelMetricsSerializer(read_only=True)
    model_type_display = serializers.CharField(source="get_model_type_display", read_only=True)
    status_display = serializers.CharField(source="get_status_display", read_only=True)
    duration_seconds = serializers.SerializerMethodField()

    class Meta:
        model = TrainingRun
        fields = [
            "id", "name", "model_type", "model_type_display",
            "status", "status_display", "created_at", "completed_at",
            "duration_seconds", "parameters", "metrics",
            "plot_confusion_path", "plot_roc_path",
            "plot_shap_path", "plot_feature_importance_path",
            "error_message",
        ]

    def get_duration_seconds(self, obj):
        if obj.completed_at and obj.created_at:
            return (obj.completed_at - obj.created_at).total_seconds()
        return None


class TrainRequestSerializer(serializers.Serializer):
    model_type = serializers.ChoiceField(
        choices=["xgboost", "random_forest", "mlp", "autoencoder", "hybrid"],
        default="xgboost",
    )
    apply_smote = serializers.BooleanField(default=True)
    test_size = serializers.FloatField(default=0.15, min_value=0.05, max_value=0.4)


class PredictionSerializer(serializers.ModelSerializer):
    verdict_display = serializers.CharField(source="get_verdict_display", read_only=True)

    class Meta:
        model = Prediction
        fields = [
            "id", "created_at", "verdict", "verdict_display",
            "confidence_score", "anomaly_score", "is_alert",
            "raw_probabilities",
        ]


class PredictRequestSerializer(serializers.Serializer):
    features = serializers.DictField(child=serializers.FloatField())
    run_id = serializers.IntegerField(required=False, help_text="ID du TrainingRun à utiliser")
