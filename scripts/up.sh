#!/usr/bin/env bash
# 启动平台，并按官方方式拉起 CVAT Community。不修改 CVAT 仓库。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CVAT_VERSION="${CVAT_VERSION:-v2.28.0}"
CVAT_DIR="$ROOT/third_party/cvat"

if [[ ! -f "$CVAT_DIR/docker-compose.yml" ]]; then
  git clone --depth 1 --branch "$CVAT_VERSION" https://github.com/cvat-ai/cvat.git "$CVAT_DIR"
fi

docker network inspect kmlops >/dev/null 2>&1 || docker network create kmlops
docker compose -f "$ROOT/docker-compose.yml" up -d --build

export CVAT_HOST="${CVAT_HOST:-localhost}"
docker compose -f "$CVAT_DIR/docker-compose.yml" -f "$ROOT/deploy/cvat.override.yml" up -d

echo "等待标注服务完成数据库迁移…"
ready=0
for _ in $(seq 1 60); do
  if docker exec cvat_server python3 /home/django/manage.py showmigrations >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 5
done

if [[ "$ready" == "1" ]]; then
  docker exec cvat_server python3 /home/django/manage.py shell -c \
    "from django.contrib.auth.models import User
if not User.objects.filter(username='cvat').exists():
    User.objects.create_superuser('cvat', 'cvat@localhost', 'cvat-local')
print('cvat user ready')"
else
  echo "标注服务还没就绪。稍后在容器里执行官方的 createsuperuser，用户名 cvat，密码 cvat-local。"
fi

if [[ "${WITH_LABEL_STUDIO:-1}" == "1" ]]; then
  docker compose -f "$ROOT/deploy/label-studio.yml" up -d
  echo "文本标注    http://localhost:8081   账号 labelstudio / labelstudio-local"
  echo "文本回调    change-me-ls-webhook （与 KMLOPS_LABEL_STUDIO_WEBHOOK_SECRET 相同）"
else
  echo "已跳过 Label Studio。需要时再执行 WITH_LABEL_STUDIO=1 bash scripts/up.sh"
fi

echo "网页        http://127.0.0.1:47123"
echo "API         http://127.0.0.1:47121/docs"
echo "图像标注    http://localhost:8080"
echo "平台管理员  admin / changeme-admin"
echo "标注账号    cvat / cvat-local"
echo "回调密钥    change-me-webhook （与 KMLOPS_CVAT_WEBHOOK_SECRET 相同，请一并修改）"
