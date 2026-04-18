#!/usr/bin/env bash
# =============================================================================
# start.sh — Lance le backend Django + le frontend React en développement
# Usage : bash scripts/start.sh
# =============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}╔══════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   IDS Hybride — Démarrage du projet  ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════╝${NC}\n"

# ── Backend ──────────────────────────────────────────────────────────
echo -e "${YELLOW}▶ Backend Django…${NC}"
cd "$BACKEND_DIR"

if [ ! -d "venv" ]; then
  echo "  Création du virtualenv…"
  python3 -m venv venv
fi

source venv/bin/activate

echo "  Installation des dépendances…"
pip install -q -r requirements.txt

if [ ! -f ".env" ]; then
  echo "  Copie de .env.example → .env"
  cp .env.example .env
fi

echo "  Migrations…"
python manage.py migrate --run-syncdb 2>/dev/null || python manage.py migrate

echo -e "${GREEN}  ✓ Backend prêt${NC}"

# ── Frontend ─────────────────────────────────────────────────────────
echo -e "${YELLOW}▶ Frontend React…${NC}"
cd "$FRONTEND_DIR"

if [ ! -d "node_modules" ]; then
  echo "  npm install…"
  npm install --silent
fi
echo -e "${GREEN}  ✓ Frontend prêt${NC}\n"

# ── Lancement parallèle ───────────────────────────────────────────────
echo -e "${GREEN}Démarrage des serveurs…${NC}"
echo -e "  Backend  → ${BLUE}http://localhost:8000${NC}"
echo -e "  Frontend → ${BLUE}http://localhost:5173${NC}"
echo -e "  Admin    → ${BLUE}http://localhost:8000/admin${NC}\n"

cd "$BACKEND_DIR"
source venv/bin/activate
python manage.py runserver 8000 &
BACKEND_PID=$!

cd "$FRONTEND_DIR"
npm run dev &
FRONTEND_PID=$!

# Arrêt propre sur Ctrl+C
trap "echo -e '\n${YELLOW}Arrêt…${NC}'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" INT TERM

wait $BACKEND_PID $FRONTEND_PID
