#!/usr/bin/env bash
# 没有 Docker 时，用这一条命令启动 API（含内嵌任务执行）和网页。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -q -r backend/requirements.txt

if [[ ! -d frontend/node_modules ]]; then
  npm ci --prefix frontend
fi

export KMLOPS_ROLE=all
export KMLOPS_EMBEDDED_WORKER=1
export KMLOPS_DATA_DIR="${KMLOPS_DATA_DIR:-$ROOT/data}"
export NEXT_PUBLIC_API_BASE="${NEXT_PUBLIC_API_BASE:-http://127.0.0.1:47121}"
echo "网页 http://127.0.0.1:47123  API http://127.0.0.1:47121"
echo "默认管理员 admin / changeme-admin ，登录后请修改。"
echo "图像标注和可选的 Label Studio 请另运行 bash scripts/up.sh 。不要 Label Studio 时加 WITH_LABEL_STUDIO=0。"

cd "$ROOT/backend"
python -m uvicorn app.main:app --host 0.0.0.0 --port 47121 &
API_PID=$!
cd "$ROOT/frontend"
npm run dev &
WEB_PID=$!

cleanup() {
  kill "$API_PID" "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
wait
