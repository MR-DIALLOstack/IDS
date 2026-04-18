from django.contrib import admin
from .models import TrainingRun, ModelMetrics, Prediction


@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ["id", "name", "model_type", "status", "created_at", "completed_at"]
    list_filter = ["status", "model_type"]
    readonly_fields = ["created_at", "completed_at"]
    ordering = ["-created_at"]


@admin.register(ModelMetrics)
class ModelMetricsAdmin(admin.ModelAdmin):
    list_display = ["training_run", "f1_macro", "auc_roc", "accuracy", "training_time_seconds"]
    readonly_fields = list(ModelMetrics._meta.get_fields().__class__.__name__ and
                           [f.name for f in ModelMetrics._meta.get_fields()])


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ["id", "verdict", "confidence_score", "is_alert", "created_at"]
    list_filter = ["verdict", "is_alert"]
    ordering = ["-created_at"]
