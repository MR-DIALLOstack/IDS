"""
Pipeline de prétraitement — CICIDS 2017
"""
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

# Colonnes à supprimer (non informatives ou causant des problèmes)
COLS_TO_DROP = [
    "Flow ID", "Source IP", "Source Port",
    "Destination IP", "Destination Port", "Timestamp",
]

# Mapping labels → catégories simplifiées
LABEL_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DoS",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack – Brute Force": "WebAttack",
    "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Infiltration": "Infiltration",
    "Bot": "Bot",
    "Heartbleed": "Heartbleed",
    "PortScan": "PortScan",
}


class DataPreprocessor:
    """
    Gère le chargement, nettoyage et préparation des données CICIDS 2017.

    Exemple d'utilisation :
        prep = DataPreprocessor(data_dir="data/raw")
        X_train, X_test, y_train, y_test = prep.fit_transform()
        prep.save(processed_dir="data/processed")
    """

    def __init__(self, data_dir: str, test_size: float = 0.15, random_state: int = 42):
        self.data_dir = Path(data_dir)
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.selected_features: list = []
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Chargement
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        """Charge et concatène tous les CSV du répertoire."""
        csv_files = list(self.data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"Aucun CSV trouvé dans {self.data_dir}")

        logger.info(f"Chargement de {len(csv_files)} fichier(s) CSV…")
        frames = []
        for f in csv_files:
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            # Convertir les colonnes numériques en float32 pour réduire l'empreinte mémoire (~50%)
            float_cols = df.select_dtypes(include=["float64"]).columns
            df[float_cols] = df[float_cols].astype("float32")
            int_cols = df.select_dtypes(include=["int64"]).columns
            df[int_cols] = df[int_cols].astype("int32")
            frames.append(df)
            logger.info(f"  {f.name} → {len(df):,} lignes")

        data = pd.concat(frames, ignore_index=True)
        logger.info(f"Total : {len(data):,} flux réseau chargés")
        return data

    # ------------------------------------------------------------------
    # Nettoyage
    # ------------------------------------------------------------------
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        import gc
        initial_size = len(df)

        # Supprimer colonnes inutiles en place
        cols_present = [c for c in COLS_TO_DROP if c in df.columns]
        df.drop(columns=cols_present, inplace=True)
        gc.collect()

        # Renommer la colonne cible en place
        if "Label" in df.columns:
            df.rename(columns={"Label": "label"}, inplace=True)
        elif " Label" in df.columns:
            df.rename(columns={" Label": "label"}, inplace=True)

        # Mapper les labels vers catégories simplifiées
        df["label"] = df["label"].map(LABEL_MAP).fillna("Other")

        # Supprimer doublons en place
        df.drop_duplicates(inplace=True)
        gc.collect()

        # Gérer valeurs infinies en place
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Supprimer colonnes avec > 40% de NaN
        threshold = 0.4
        min_count = int(len(df) * (1 - threshold))
        cols_to_keep = df.columns[df.count() >= min_count].tolist()
        df = df[cols_to_keep]
        gc.collect()

        # Imputer NaN restants par la médiane colonne par colonne (évite les copies massives)
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isna().any():
                df[col].fillna(df[col].median(), inplace=True)

        removed = initial_size - len(df)
        logger.info(f"Nettoyage : {removed:,} lignes supprimées ({removed/initial_size:.1%})")
        return df

    # ------------------------------------------------------------------
    # Feature selection
    # ------------------------------------------------------------------
    def select_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Supprime les features quasi-constantes et hautement corrélées."""
        # Variance quasi-nulle
        selector = VarianceThreshold(threshold=0.01)
        selector.fit(X)
        X = X.loc[:, selector.get_support()]

        # Corrélation > 0.95
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
        X = X.drop(columns=to_drop)

        self.selected_features = X.columns.tolist()
        logger.info(f"Features retenues : {len(self.selected_features)}")
        return X

    # ------------------------------------------------------------------
    # Pipeline complet
    # ------------------------------------------------------------------
    def fit_transform(
        self, apply_smote: bool = True
    ) -> tuple:
        """
        Retourne (X_train, X_test, y_train, y_test, feature_names, class_names)
        """
        df = self.load_data()
        df = self.clean(df)

        X = df.drop(columns=["label"])
        y_raw = df["label"]

        # Encoder les labels
        y = self.label_encoder.fit_transform(y_raw)
        class_names = self.label_encoder.classes_.tolist()
        logger.info(f"Classes : {class_names}")

        # Garder seulement les colonnes numériques
        X = X.select_dtypes(include=[np.number])

        # Sélection de features
        X = self.select_features(X)
        feature_names = self.selected_features

        # Split stratifié
        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Normalisation (fit sur train uniquement)
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        # SMOTE sur l'ensemble d'entraînement uniquement
        if apply_smote:
            try:
                smote = SMOTE(random_state=self.random_state, k_neighbors=3)
                X_train, y_train = smote.fit_resample(X_train, y_train)
                logger.info(f"SMOTE : X_train → {X_train.shape}")
            except Exception as e:
                logger.warning(f"SMOTE ignoré : {e}")

        self.is_fitted = True
        logger.info(
            f"Train : {X_train.shape} | Test : {X_test.shape}"
        )
        return X_train, X_test, y_train, y_test, feature_names, class_names

    def save(self, processed_dir: str):
        """Sauvegarde les artefacts de prétraitement."""
        import joblib
        out = Path(processed_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, out / "scaler.pkl")
        joblib.dump(self.label_encoder, out / "label_encoder.pkl")
        joblib.dump(self.selected_features, out / "selected_features.pkl")
        logger.info(f"Artefacts de prétraitement sauvegardés dans {out}")

    def load_artifacts(self, processed_dir: str):
        """Recharge les artefacts pour l'inférence."""
        import joblib
        out = Path(processed_dir)
        self.scaler = joblib.load(out / "scaler.pkl")
        self.label_encoder = joblib.load(out / "label_encoder.pkl")
        self.selected_features = joblib.load(out / "selected_features.pkl")
        self.is_fitted = True
