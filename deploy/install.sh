#!/usr/bin/env bash
# 服务器首次初始化：安装 Nginx / Python 依赖 / Node.js / Docker / swap
# 用法：sudo bash deploy/install.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "请用 root 运行：sudo bash deploy/install.sh"
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

apt update
apt install -y \
  nginx \
  python3-venv \
  python3-pip \
  python3-dev \
  build-essential \
  libpq-dev \
  unzip \
  rsync \
  curl \
  ca-certificates \
  apache2-utils

# Node.js 20
if ! command -v node >/dev/null 2>&1; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
  apt install -y nodejs
fi

# Docker（已经预装则跳过）
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker

# Compose 插件
if ! docker compose version >/dev/null 2>&1; then
  apt install -y docker-compose-plugin
fi

# 2G swap，防止构建前端或解析文档时内存瞬时打满
if ! swapon --show | grep -q '/swapfile'; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

timedatectl set-timezone Asia/Shanghai
systemctl enable --now nginx

echo
echo "==================== 安装结果 ===================="
nginx -v
node -v
npm -v
python3 --version
docker --version
docker compose version
free -h
echo "=================================================="
