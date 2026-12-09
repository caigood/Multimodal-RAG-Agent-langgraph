# 服务器部署说明

适用于 Ubuntu 22.04 / 24.04，项目目录固定为 `/opt/rag`。

## 1. 首次初始化

```bash
cd /opt/rag
sudo bash deploy/install.sh
```

## 2. 配置环境变量

```bash
cd /opt/rag/backend
cp .env.example .env
nano .env
chmod 600 .env
```

至少填写 `DASHSCOPE_API_KEY`、`LLM_MODEL`、OSS 凭据。

服务器上的数据库地址使用 `127.0.0.1`：

```env
PG_HOST=127.0.0.1
PG_PORT=5432
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
SSL_VERIFY=true
```

## 3. 部署

```bash
cd /opt/rag
sudo bash deploy/deploy.sh
```

脚本会完成：

- `docker compose up -d`
- 创建 Python 虚拟环境并安装依赖
- `npm ci && npm run build`
- 把 `frontend/dist` 发布到 `/var/www/rag`
- 安装并重启 `rag-backend` systemd 服务
- 检查 Nginx 配置并 reload

## 4. 安全组

只开放：

- 22（SSH，建议只对自己的 IP）
- 80（HTTP，所有 IP）
- 443（HTTPS，有域名后）

不要开放 5432、19530、8080。Compose 已把这些端口绑定到 `127.0.0.1`。

## 5. 可选：Nginx 基础认证

```bash
htpasswd -c /etc/nginx/.htpasswd raguser
```

编辑 `/etc/nginx/sites-available/rag`，取消这两行注释：

```nginx
auth_basic "RAG";
auth_basic_user_file /etc/nginx/.htpasswd;
```

然后：

```bash
nginx -t && systemctl reload nginx
```

## 6. 日常更新

```bash
cd /opt/rag
sudo bash deploy/deploy.sh
```

## 7. 查看日志

```bash
journalctl -u rag-backend -f
docker compose logs -f milvus
tail -f /var/log/nginx/error.log
```
