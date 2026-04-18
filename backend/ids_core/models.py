from django.db import models
import json


class TrainingRun(models.Model):
    """Enregistre chaque session d'entraînement ML."""

    STATUS_CHOICES = [
        ("pending", "En attente"),
        ("running", "En cours"),
        ("completed", "Terminé"),
        ("failed", "Échec"),
    ]

    MODEL_CHOICES = [
        ("xgboost", "XGBoost"),
        ("random_forest", "Random Forest"),
        ("mlp", "MLP (Réseau de neurones)"),
        ("autoencoder", "Autoencoder (Non supervisé)"),
        ("hybrid", "Modèle Hybride"),
    ]

    name = models.CharField(max_length=200, blank=True)
    model_type = models.CharField(max_length=50, choices=MODEL_CHOICES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    # Paramètres d'entraînement (JSON)
    parameters = models.JSONField(default=dict)

    # Chemins des artefacts
    model_path = models.CharField(max_length=500, blank=True)
    plot_confusion_path = models.CharField(max_length=500, blank=True)
    plot_roc_path = models.CharField(max_length=500, blank=True)
    plot_shap_path = models.CharField(max_length=500, blank=True)
    plot_feature_importance_path = models.CharField(max_length=500, blank=True)

    # Message d'erreur si échec
    error_message = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Session d'entraînement"

    def __str__(self):
        return f"{self.get_model_type_display()} — {self.created_at:%d/%m/%Y %H:%M}"


class ModelMetrics(models.Model):
    """Métriques de performance associées à un entraînement."""

    training_run = models.OneToOneField(
        TrainingRun, on_delete=models.CASCADE, related_name="metrics"
    )

    # Métriques globales
    accuracy = models.FloatField(null=True, blank=True)
    precision_macro = models.FloatField(null=True, blank=True)
    recall_macro = models.FloatField(null=True, blank=True)
    f1_macro = models.FloatField(null=True, blank=True)
    auc_roc = models.FloatField(null=True, blank=True)
    false_positive_rate = models.FloatField(null=True, blank=True)

    # Métriques par classe (JSON)
    per_class_report = models.JSONField(default=dict)

    # Données pour la matrice de confusion (JSON sérialisé)
    confusion_matrix_data = models.JSONField(default=list)

    # Labels des classes
    class_labels = models.JSONField(default=list)

    # Temps d'entraînement en secondes
    training_time_seconds = models.FloatField(null=True, blank=True)

    # Nombre de samples entraînement / test
    n_train_samples = models.IntegerField(null=True, blank=True)
    n_test_samples = models.IntegerField(null=True, blank=True)
    n_features = models.IntegerField(null=True, blank=True)

    class Meta:
        verbose_name = "Métriques du modèle"

    def __str__(self):
        return f"Métriques — {self.training_run}"


class Prediction(models.Model):
    """Résultat de prédiction sur un flux réseau."""

    VERDICT_CHOICES = [
        ("BENIGN", "Trafic normal"),
        ("DoS", "Attaque DoS/DDoS"),
        ("BruteForce", "Brute Force"),
        ("WebAttack", "Attaque Web"),
        ("Infiltration", "Infiltration"),
        ("Anomaly", "Anomalie (non supervisé)"),
    ]

    training_run = models.ForeignKey(
        TrainingRun, on_delete=models.SET_NULL, null=True, related_name="predictions"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    # Données d'entrée (JSON des features du flux)
    input_features = models.JSONField(default=dict)

    # Résultat
    verdict = models.CharField(max_length=50, choices=VERDICT_CHOICES)
    confidence_score = models.FloatField()  # 0.0 → 1.0
    anomaly_score = models.FloatField(null=True, blank=True)  # Pour non supervisé

    # Résultat brut du modèle
    raw_probabilities = models.JSONField(default=dict)

    is_alert = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Prédiction"

    def __str__(self):
        return f"{self.verdict} ({self.confidence_score:.2%}) — {self.created_at:%d/%m %H:%M}"
