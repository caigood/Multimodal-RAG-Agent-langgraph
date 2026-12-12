# 🧠 Knowledge Base RAG System 智能 RAG Agent

> 基于 LangGraph + Milvus 的企业级知识库问答系统，支持多轮对话、混合检索、Rerank、图文解析、Excel 结构化切分，以及 Supervisor 多智能体协作。

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi" />
  <img src="https://img.shields.io/badge/Vue-3-brightgreen?logo=vue.js" />
  <img src="https://img.shields.io/badge/Milvus-2.x-blue" />
  <img src="https://img.shields.io/badge/LangGraph-latest-orange" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

---

## ✨ 功能亮点

- **LangGraph 知识库工作流** — `analyze_query → 检索策略 → 单/多文档检索 → Rerank → 检索门控 → 生成/降级`，节点、条件边和重试环都在 `backend/agents/knowledge/graph.py` 中。
- **多轮对话记忆** — 基于 LangGraph checkpointer，以 `session_id` 作为 `thread_id`；Linux / Docker 使用 PostgreSQL `AsyncPostgresSaver`，Windows Proactor 或连接异常时降级为进程内 `MemorySaver`。
- **指代/省略改写** — 存在历史且当前问题含明确指代或省略时，调用一次查询分析模型，同时产出 `standalone_query`（生成用）、`search_query`（检索用）和 `query_type`（single/multi）。
- **混合检索** — Dense（语义）+ BM25（关键词）+ RRF 融合；支持可选 Rerank 精排。
- **Rerank** — 集成 DashScope `qwen3-rerank`；文本知识库可开启，多模态知识库自动跳过。
- **检索证据门控** — 生成前检查证据是否为空；有 rerank 分数时按 top-3 平均相关性判断，否则只要有证据就继续生成。失败时最多按配置重试一次，预算耗尽后返回 fallback。
- **图文知识库** — 支持 PDF/DOCX 图片提取，文本向量 + 图片向量联合检索，答案中的图片占位符可回填 OSS 预签名 URL。
- **Excel 结构化切分** — 逐 sheet 配置列选择和别名，每行转为 `key=value` 形式，便于 LLM 理解表格。
- **切分与向量化解耦** — 切分完成后先人工审查，再手动触发“上传向量库”；大文件分批处理，失败可重试。
- **每库独立检索配置** — top_k、group_size、Rerank、`memory_turns`、检索门控参数等保存在知识库记录中，由后端读取。
- **SSE 问答接口** — 图执行期间发送保活注释；完整答案生成后通过 `meta` / `delta` / `done` 事件分片返回。注意：当前不是模型 token 级实时流。
- **Supervisor 多智能体** — 统一入口按意图路由到 Knowledge / Email / Search；Email 走 SMTP，Search 走 Tavily。
- **模型列表可配置** — `.env` 的 `LLM_MODELS` 决定前端模型下拉列表，`LLM_MODEL` 为默认模型；文本调用统一走阿里云 DashScope 的 OpenAI 兼容接口，多模态生成走 DashScope 原生接口。

---

## 🚀 快速开始

### 1. 配置环境变量

```bash
cd backend
cp .env.example .env
```

编辑 `backend/.env`，至少填写 `DASHSCOPE_API_KEY`、`LLM_MODEL`、OSS 凭据和数据库连接信息。

> `backend/.env` 含密钥，已被 `.gitignore` 忽略，不要提交到 Git。

### 2. 启动基础服务

在项目根目录执行：

```bash
docker compose up -d
# 首次启动需等待 30-60 秒，直到所有服务变为 healthy
docker compose ps
```

### 3. 启动后端

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

后端默认运行在 `http://127.0.0.1:8000`，启动时自动建表并初始化 LangGraph checkpointer。

### 4. 启动前端

```bash
cd frontend
npm install
npm run dev
```

前端默认运行在 `http://127.0.0.1:5173`。

---

## ⚙️ 模型与向量配置

### 文本模型

前端模型选择器与 `GET /api/v1/models` 返回 `LLM_MODELS` 配置的模型列表，默认选中 `LLM_MODEL`。

| 变量 | 是否必填 | 用途 |
|------|----------|------|
| `LLM_MODEL` | 是 | 默认模型；前端默认选中，不在 `LLM_MODELS` 中时自动并入列表 |
| `LLM_MODELS` | 否 | 前端可选模型列表，逗号分隔；留空则只有 `LLM_MODEL` |
| `LLM_CLEAN_MODEL` | 否 | 检索重试时的查询改写；缺省回退 `LLM_MODEL` |
| `LLM_QUERY_ANALYSIS_MODEL` | 否 | 指代消解/问题分析；缺省回退 `LLM_CLEAN_MODEL`，再回退 `LLM_MODEL` |
| `DASHSCOPE_COMPATIBLE_BASE_URL` | 否 | DashScope OpenAI 兼容接口地址，默认 `https://dashscope.aliyuncs.com/compatible-mode/v1` |

说明：

- `ChatOpenAI` 在这里只是客户端库，实际请求仍然发往阿里云 DashScope 的 compatible-mode，不是 OpenAI 官方平台。多模态生成仍使用 DashScope 原生 `MultiModalConversation`。
- 多模态知识库不再单独配置视觉模型，与普通问答共用前端选中的模型。因此 `LLM_MODELS` 中的每个模型都必须支持图片输入；Supervisor 模式还会用于 function calling，请确认所选模型同时支持工具调用。
- 修改 `LLM_MODEL` / `LLM_MODELS` 后需要重启后端（配置在进程启动时加载），前端刷新即可，无需重新构建。

### Embedding

| 变量 | 用途 |
|------|------|
| `EMBEDDING_MODEL` | 标准（纯文本）知识库向量模型，默认 `text-embedding-v4` |
| `MULTIMODAL_EMBEDDING_MODEL` | 多模态知识库向量模型，默认 `qwen3-vl-embedding` |
| `EMBEDDING_BATCH_SIZE` | 单批文本数量，按模型限制调整 |

每个知识库在创建时保存自己的 `vector_dim`。如果更换了 Embedding 模型，旧知识库需要重新向量化；后端只会在模型不一致时打印告警，不会自动迁移旧向量。

---

## 🗺️ RAG 流水线

```mermaid
graph LR
    A[用户提问] --> B[analyze_query<br/>本地快速通道 / 指代消解<br/>standalone + search + single / multi]
    B --> C[determine_retrieval_strategy<br/>keyword / hybrid]
    C --> E{single / multi}
    E -->|single_doc| F[single_doc_retrieve<br/>混合或多模态检索]
    E -->|multi_doc| G[multi_doc_retrieve<br/>分组或多模态检索]
    F --> I[select_top_k_chunks<br/>可选 rerank]
    G --> I
    I --> J{retrieval_quality<br/>生成前证据门控}
    J -->|pass| K[generate_answer]
    J -->|retry| L[rewrite_retrieval_query<br/>仅更新 search_query]
    L --> E
    J -->|重试耗尽| M[fallback_answer]
    K --> N[finalize_metrics]
    M --> N
    N --> O[END]
```

### 检索门控的真实行为

- 证据为空：失败，进入 fallback 或重试；
- 存在 `rerank_score`：取 top-3 平均值，与 `retrieval_quality_threshold` 比较；
- 没有 rerank 分数：只要有证据就通过。RRF 分数不是 0-1 相似度，因此不会拿它当相关性阈值。

> 该门控只评估“检索证据是否可用”，**不校验最终答案的事实正确性、引用完整性或无依据断言**。

### Supervisor 多智能体架构

```mermaid
graph TD
    A[Supervisor Agent] -->|工具调用| B[Knowledge Agent]
    A -->|工具调用| C[Email Agent]
    A -->|工具调用| D[Search Agent]
    B --> E[本地知识库问答\nMilvus]
    C --> F[SMTP 邮件发送\n总结/报告/问答结果外发]
    D --> G[Tavily 联网搜索\n实时信息/新闻/天气]
    E --> A
    F --> A
    G --> A
```

> Supervisor 将 Knowledge / Search / Email 子智能体包装为工具进行调用。注意：知识库问答需要传入具体的 `collection`；日常知识库问答建议直接使用前端的“知识库”模式，或调用 `/api/v1/knowledge/*`。

---

## 🛠️ 技术栈

| 层 | 技术 |
|----|------|
| 后端框架 | FastAPI + Uvicorn |
| Agent 编排 | LangGraph（StateGraph + ToolNode；AsyncPostgresSaver / MemorySaver） |
| LLM | 阿里云 DashScope：文本走 OpenAI 兼容接口，多模态走原生接口 |
| Embedding | `text-embedding-v4` / `qwen3-vl-embedding`（按知识库类型选择） |
| Rerank | DashScope `qwen3-rerank` |
| 向量数据库 | Milvus Standalone |
| 业务数据库 | PostgreSQL |
| 对象存储 | 阿里云 OSS |
| 联网搜索 | Tavily Search API |
| 邮件发送 | SMTP（系统统一发件邮箱） |
| 前端 | Vue 3 + Vite + Element Plus |

---

## 📁 项目结构

```text
├── docker-compose.yml
├── backend/
│   ├── app/
│   │   ├── api/v1/           # REST API 路由
│   │   ├── core/             # 配置、日志、异常、Prompt、LLM 客户端、checkpointer
│   │   ├── services/         # 业务逻辑（检索、Rerank、文档、会话等）
│   │   └── db/               # Repository 层
│   └── agents/
│       ├── knowledge/        # RAG Agent（核心流水线）
│       ├── specialized/      # Search / Email 等专业子 Agent
│       └── supervisor/       # Supervisor Agent（多智能体路由）
├── frontend/
│   └── src/
│       ├── components/       # Vue 组件
│       ├── views/            # 页面视图
│       └── services/         # API 调用
└── README.md
```

---

## 🔌 主要接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/health` | 健康检查 |
| GET | `/api/v1/models` | 可用模型列表（来自 `LLM_MODELS`） |
| POST | `/api/v1/knowledge/` | 知识库问答（非流式） |
| POST | `/api/v1/knowledge/stream` | 知识库问答（SSE） |
| POST | `/api/v1/chat/` | Supervisor 普通对话 |
| GET/POST | `/api/v1/conversations` | 会话列表 / 新建会话 |
| GET | `/api/v1/conversations/{id}/messages` | 会话消息 |
| DELETE | `/api/v1/conversations/{id}` | 删除会话 |
| GET/POST | `/api/v1/admin/collections` | 知识库列表 / 创建知识库 |

---

## 📄 文件格式说明

当前稳定支持：

- `.pdf`
- `.docx`
- `.txt`
- `.md`
- `.xlsx`

以下格式暂未可靠支持，请不要依赖：

- `.doc`：不是 OOXML，`python-docx` 无法解析
- `.ppt` / `.pptx`：当前没有 PPT 解析器，二进制会被当文本解码
- `.xls`：需要额外的 `xlrd` 依赖，当前环境未安装

多模态知识库：

- PDF / DOCX 可提取图片并生成图片占位符；
- 单文件上传入口当前只接受 PDF；
- Word 建议通过“类目上传”使用 `.docx`。

---

## 🔧 服务端口

| 服务 | 端口 |
|------|------|
| 后端 API | 8000 |
| 前端 | 5173 |
| PostgreSQL | 5432（docker-compose 默认；以 `backend/.env` 的 `PG_PORT` 为准） |
| Milvus | 19530 |
| Attu（Milvus GUI） | 8080 |
| MinIO API | 9010 |
| MinIO Console | 9011 |

---

## ❓ 常见问题

<details>
<summary>展开查看</summary>

**文本模型报 `url error, please check url`？**  
说明当前模型不在 DashScope 原生 `Generation.call` 的支持范围内。当前版本已统一改走 DashScope OpenAI 兼容接口；只要 `LLM_MODEL` 在 compatible-mode 可用即可。多模态生成仍走原生 `MultiModalConversation`。

**Windows 下重启后对话记忆丢失？**  
Windows 默认 `ProactorEventLoop` 不支持 psycopg 异步连接，checkpointer 会降级为 `MemorySaver`。Linux / Docker 会使用 PostgreSQL 持久化。需要本地持久化时，可改用 Docker/Linux，或在启动前切换事件循环策略。

**Milvus 启动慢？**  
首次启动需初始化 etcd 和 MinIO，等 `docker compose ps` 显示 `healthy` 再启后端。

**embedding 报 batch size 错误？**  
不同向量模型的单批上限不同，按所用模型限制调整 `.env` 中的 `EMBEDDING_BATCH_SIZE`。

**切分后 job 停在 `chunked`？**  
正常，切分与向量化解耦。在文件列表页点“上传向量库”手动触发。

**向量化大文件部分失败？**  
系统分批独立重试，失败时 job 保持 `chunked`，重新点“上传向量库”可安全重试（upsert 幂等）。

**Rerank 如何开启？**  
在知识库检索配置中将 `rerank_enabled` 设为开启，确认 DashScope 已开通 `qwen3-rerank` 权限。多模态知识库会自动跳过 rerank。

**上传同名文件报 409？**  
设计如此，防止静默覆盖。先在文件列表删除旧版本再重新上传。

**Search Agent 如何联网搜索？**  
普通对话 / Multi-Agent 模式下，Supervisor 会根据“搜索、最新、新闻、天气、实时信息”等意图调用 Search Agent。Search Agent 使用 `TAVILY_API_KEY` 调用 Tavily Search API。

**Email Agent 如何发送邮件？**  
Email Agent 使用 `.env` 中配置的系统统一 SMTP 邮箱发件。用户只需要在对话中提供收件人、主题和正文，例如“把这份总结发送给 xxx@163.com，主题为项目摘要”。

**邮件能用用户自己的邮箱发送吗？**  
当前设计是系统统一发件，不要求普通用户输入邮箱密码。若使用 QQ/163 邮箱，`SMTP_PASSWORD` 请填写 SMTP 授权码。

</details>

---

## License

MIT © 2026
