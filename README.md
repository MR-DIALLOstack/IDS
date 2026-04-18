# IDS Hybride — Détection d'Intrusions par Machine Learning
> Mémoire de fin de cycle Licence — UVBF / NEERELAB TECHNOLOGY

## Stack technique
- **Backend** : Django 4.2 + Django REST Framework
- **ML** : scikit-learn, XGBoost, Keras (autoencoder), SHAP
- **Data** : pandas, numpy
- **Visualisation** : matplotlib, seaborn
- **Frontend** : React 18 + Vite + TailwindCSS
- **Base de données** : PostgreSQL (prod) / SQLite (dev)

## Structure du projet
```
ids_project/
├── backend/               # Django
│   ├── ids_core/          # App principale (modèles, tâches ML)
│   ├── ids_api/           # API REST (endpoints)
│   ├── ml/
│   │   ├── models_saved/  # Modèles .pkl / .h5 sérialisés
│   │   └── plots/         # Graphiques générés
│   └── manage.py
├── frontend/              # React
│   └── src/
│       ├── components/    # Composants réutilisables
│       ├── pages/         # Dashboard, Training, Results
│       └── services/      # Appels API
├── scripts/               # Scripts ML autonomes
├── notebooks/             # Jupyter Notebooks exploratoires
└── data/
    ├── raw/               # CICIDS 2017 brut
    └── processed/         # Données nettoyées
```

## Démarrage rapide

### 1. Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```

### 3. Lancer un entraînement
```bash
# Via l'API
curl -X POST http://localhost:8000/api/train/ \
  -H "Content-Type: application/json" \
  -d '{"model_type": "xgboost", "test_size": 0.15}'
```

## Dataset
Télécharger CICIDS 2017 depuis :
https://www.unb.ca/cic/datasets/ids-2017.html
Placer les fichiers CSV dans `data/raw/`
