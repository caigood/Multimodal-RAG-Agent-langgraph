#!/usr/bin/env bash
# 首次部署和日常更新都用这个脚本
# 用法：sudo bash deploy/deploy.sh
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/rag}"
VENV_DIR="${VENV_DIR:-/opt/rag/venv}"
WEB_ROOT="${WEB_ROOT:-/var/www/rag}"
SERVICE_NAME="rag-backend"

if [ "$(id -u)" -ne 0 ]; then
  echo "请用 root 运行：sudo bash deploy/deploy.sh"
  exit 1
fi

cd "$APP_DIR"

# 1. 同步代码
SELF_PATH="$(readlink -f "$0")"
SELF_BEFORE="$(sha256sum "$SELF_PATH" | cut -d' ' -f1)"
if [ -d .git ]; then
  git pull --ff-only
fi
# 如果本次拉取更新了部署脚本自身，重新执行新版本，避免继续跑旧逻辑
SELF_AFTER="$(sha256sum "$SELF_PATH" | cut -d' ' -f1)"
if [ "$SELF_BEFORE" != "$SELF_AFTER" ]; then
  echo "部署脚本已更新，重新执行新版本..."
  exec bash "$SELF_PATH" "$@"
fi

# 2. 首次安装 systemd 服务
if [ ! -f "/etc/systemd/system/${SERVICE_NAME}.service" ]; then
  cp "deploy/rag-backend.service" "/etc/systemd/system/${SERVICE_NAME}.service"
  systemctl daemon-reload
  systemctl enable "$SERVICE_NAME"
fi

# 3. 首次安装 Nginx 配置
if [ ! -f /etc/nginx/sites-available/rag ]; then
  cp deploy/nginx-rag.conf /etc/nginx/sites-available/rag
  ln -sf /etc/nginx/sites-available/rag /etc/nginx/sites-enabled/rag
fi
rm -f /etc/nginx/sites-enabled/default

# 4. Python 依赖
if [ ! -x "$VENV_DIR/bin/python" ]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install -r backend/requirements.txt

# 5. 前端构建
cd "$APP_DIR/frontend"
if ! npm ci; then
  echo "npm ci 失败，改用 npm install"
  npm install
fi
npm run build

# 6. 发布静态文件
mkdir -p "$WEB_ROOT"
find "$WEB_ROOT" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
cp -a dist/. "$WEB_ROOT"/
chown -R www-data:www-data "$WEB_ROOT"

# 7. 启动/重启
cd "$APP_DIR"
# MinIO 镜像以非 root 用户 65532 运行，需要把数据目录属主改成它
mkdir -p volumes/minio
chown -R 65532:65532 volumes/minio
# 首次启动 Milvus 可能较久，依赖健康检查偶尔会让 compose 返回非零，
# 这里重试一次，避免整个部署被误中断
if ! docker compose up -d; then
  echo "部分容器首次启动未就绪，30 秒后重试..."
  sleep 30
  docker compose up -d
fi

# 等待 PostgreSQL healthy，避免后端启动时连不上库
for _ in $(seq 1 60); do
  pg_health="$(docker inspect -f '{{.State.Health.Status}}' kb-postgres 2>/dev/null || true)"
  [ "$pg_health" = "healthy" ] && break
  sleep 2
done

systemctl restart "$SERVICE_NAME"
nginx -t
systemctl reload nginx

sleep 5
echo
echo "部署完成，健康检查："
if curl -fsS --max-time 10 http://127.0.0.1:8000/api/v1/health; then
  echo
  echo "后端正常，浏览器访问 http://<公网IP>/ 即可"
else
  echo
  echo "后端健康检查失败，最近日志如下："
  journalctl -u "$SERVICE_NAME" -n 80 --no-pager || true
  exit 1
fi
echo
