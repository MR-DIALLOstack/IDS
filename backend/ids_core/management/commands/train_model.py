"""
Commande Django pour lancer un entraînement ML depuis le terminal.

Usage :
    python manage.py train_model --model xgboost --smote
    python manage.py train_model --model hybrid --no-smote --test-size 0.2
"""
from django.core.management.base import BaseCommand
from ids_core.services import TrainingService


class Command(BaseCommand):
    help = "Lance l'entraînement d'un modèle ML sur CICIDS 2017"

    def add_arguments(self, parser):
        parser.add_argument(
            "--model", "-m",
            default="xgboost",
            choices=["xgboost", "random_forest", "mlp", "autoencoder", "hybrid"],
            help="Type de modèle à entraîner (défaut : xgboost)",
        )
        parser.add_argument(
            "--smote", action="store_true", default=True,
            help="Appliquer SMOTE pour équilibrer les classes (défaut : activé)",
        )
        parser.add_argument(
            "--no-smote", action="store_false", dest="smote",
            help="Désactiver SMOTE",
        )
        parser.add_argument(
            "--test-size", type=float, default=0.15,
            help="Proportion du jeu de test (défaut : 0.15)",
        )

    def handle(self, *args, **options):
        model_type = options["model"]
        apply_smote = options["smote"]
        test_size = options["test_size"]

        self.stdout.write(
            self.style.NOTICE(
                f"\n→ Lancement entraînement : {model_type.upper()}"
                f" | SMOTE={apply_smote} | test_size={test_size}\n"
            )
        )

        service = TrainingService()
        run = service.run_training(
            model_type=model_type,
            apply_smote=apply_smote,
            test_size=test_size,
        )

        if run.status == "completed":
            m = getattr(run, "metrics", None)
            self.stdout.write(self.style.SUCCESS(f"\n✓ Entraînement terminé — Run #{run.id}"))
            if m:
                self.stdout.write(f"  F1-score  : {m.f1_macro:.4f}")
                self.stdout.write(f"  AUC-ROC   : {m.auc_roc:.4f}" if m.auc_roc else "  AUC-ROC   : N/A")
                self.stdout.write(f"  Précision : {m.accuracy:.4f}")
                self.stdout.write(f"  Durée     : {m.training_time_seconds:.1f}s\n")
        else:
            self.stdout.write(self.style.ERROR(f"\n✗ Échec — {run.error_message}\n"))
