from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import TrainingRunViewSet, PredictionViewSet

router = DefaultRouter()
router.register(r"runs", TrainingRunViewSet, basename="runs")
router.register(r"predictions", PredictionViewSet, basename="predictions")

urlpatterns = [
    path("", include(router.urls)),
]
