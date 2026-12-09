<h1 align="center">JobHunter · 智能求职与模拟面试多 Agent 工作台</h1>

<p align="center"><strong>岗位采集匹配 · 简历诊断 · 读懂简历深挖追问 · 实时语音与飞书随时开面 · 全链路可复盘。</strong></p>

<p align="center">
  <a href="#核心能力">核心能力</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#实时语音与飞书面试配置">语音与飞书</a> ·
  <a href="#graphrag三图引擎">GraphRAG 三图</a> ·
  <a href="#技术栈与目录结构">技术栈与目录</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Next.js-16-111827?logo=nextdotjs&logoColor=white" alt="Next.js 16">
  <img src="https://img.shields.io/badge/LangGraph-1.2-10B981" alt="LangGraph 1.2">
  <img src="https://img.shields.io/badge/PostgreSQL-16-336791?logo=postgresql&logoColor=white" alt="PostgreSQL 16">
</p>

JobHunter 是一个面向技术求职全流程的 AI 工作台，打通了**岗位采集与匹配 → 简历解析与诊断 → Multi-Agent 模拟面试 → 手撕算法判题 → 可解释复盘与成长追踪**闭环。

系统底层由 **LangGraph Multi-Agent 面试引擎**（带持久化检查点与并发围栏）驱动，结合 **GraphRAG 三图检索（MG / SG / TG）**、**阿里云百炼双阶段实时语音识别**、**飞书官方长连接私聊面试**以及 **Windows 宿主机 JobHunter 岗位工作台桥接**，既可以在浏览器完成深度技术面与手撕编程，也能在手机飞书里随时利用碎片时间刷模拟面试。

---

## 核心能力

| 模块 | 页面 / 入口 | 提供的能力 |
| --- | --- | --- |
| **岗位工作台** | `/jobs` | 通过 Nginx 网关桥接宿主机 JobHunter（7861），支持多平台岗位采集、完整 JD 补全、AI 简历匹配打分、批量打招呼/投递、定时调度，并一键针对目标岗位发起模拟面试。 |
| **简历管理与诊断** | `/resume/upload`<br>`/resume/review` | 支持 PDF / DOCX / TXT 简历上传与结构化解析，提取项目与技术栈画像；提供简历优化诊断与导出；未上传时提供默认虚拟简历体验。 |
| **Multi-Agent 模拟面试** | `/interview/new`<br>`/interview/[id]` | 基于简历、目标岗位与企业规划完整面或专项面（项目深挖 / 八股 / 算法 / HR）；根据候选人实时作答触发追问，并行完成评分与反馈。 |
| **双阶段云端语音面试** | `/ws/voice/asr`<br>`/api/voice/*` | 零本地大模型依赖：说话时通过百炼 `qwen3-asr-flash-realtime` 实时流式上屏（自动注入简历与题目热词），停麦后由 `qwen3.8-omni-flash` 二次高精度精修；面试官播报采用 `edge-tts` + 本地缓存。 |
| **飞书面试（长连接）** | `/feishu`<br>`/api/auth/feishu/*` | 网页 OAuth 绑定飞书账号，后端内置 `lark-oapi` 官方 WebSocket 长连接，**本地运行无需公网域名或内网穿透**；支持手机/电脑飞书私聊自然语言开面、续面、暂停，记录实时同步回网页。 |
| **手撕算法与判题** | `/interview/[id]`<br>`/api/code/*` | 内置 Monaco 编辑器，支持 Python / Java / C++ / Go 模板、示例自测与随机对拍；代码执行结果决定判题结论，模型负责复杂度与代码风格点评。 |
| **复盘报告与历史管理** | `/report/[id]`<br>`/history` `/growth` | 能力雷达、逐题点评、参考答案、节点级执行 Trace（`/report/[id]/trace`）、Word / PDF 导出、跨场次成长档案；支持历史记录单场永久删除（含二次确认、缓存失效与 TG 回滚）。 |
| **可观测性与运营后台** | `/admin/*`<br>`/admin/observability` | 节点级执行 Trace、运行指标、Token 用量统计、标签错配审核队列、每日一题、系统日志与用户/会话治理。 |

---

## 系统架构

```mermaid
flowchart TD
    UserWeb["浏览器端 (Next.js 16 + Monaco + WebAudio PCM)"] --> Nginx["Nginx 统一网关 (:8080)"]
    UserFeishu["手机/电脑飞书私聊"] <-->|"官方 WebSocket 长连接 (无需公网)"| FeishuWS["Feishu WS Listener + OpenAPI"]

    Nginx -->|"/api/* & /ws/*"| Backend["FastAPI 后端 (:8001)"]
    Nginx -->|"/api/jobhunter/* (X-JobHunter-Gateway)"| WinJH["Windows 宿主机 JobHunter (:7861)"]
    FeishuWS <--> Backend

    subgraph Engine["LangGraph Multi-Agent 面试引擎"]
        CreateG["create_graph (简历解析 / 备题规划)"]
        TurnG["turn_graph (主问 / 动态追问 / 并行评分 / 算法判题)"]
        FinalG["finalize_subgraph (终评汇总 / 报告生成)"]
    end

    Backend --> Engine
    Backend --> Voice["双阶段云端语音 (qwen3-asr-flash-realtime + qwen3.8-omni-flash + edge-tts)"]
    Backend --> Obs["可观测性 (Node Trace / Metrics / Usage)"]

    Engine --> GraphRAG["GraphRAG 三图 (MG / SG 不可变快照 + TG 在线沉淀)"]
    Engine --> PG["PostgreSQL 16 (业务数据 + LangGraph PostgresSaver 检查点)"]
    Engine --> Redis["Redis 7 (状态缓存 / 限流 / 并发锁)"]
    Engine --> Judge["代码判题 (本地开发容器 / 生产 Rootless 隔离沙箱)"]
```

### LangGraph Multi-Agent 编排与可靠性设计

- **三图分段编排**（`backend/app/services/interview_graph/`）：
  - `create_graph.py`：解析简历项目画像、执行双路图召回、编排题单与本场拷打链候选；
  - `turn_graph.py`：沿题单推进主问，结合当前回答、本场拷打链和历史 TG 经验决定是否追问，同时并行执行评分官评阅；
  - `finalize_subgraph.py`：汇总整场问答与分维度得分，生成结构化复盘报告并更新成长档案。
- **持久化检查点与单写者围栏**（`checkpointer.py`）：
  - 使用 `langgraph-checkpoint-postgres`（本地也可回退 SQLite）独立保存图级 superstep 检查点；
  - 通过 `claim_version` 单写者围栏防止并发提交踩踏，配合建场超时恢复机制，确保进程异常或容器重启后不丢进度。

---

## GraphRAG：三图引擎

三图通过「业务场景」与「知识点」双锚点互联，分别负责结构化知识、业务场景与追问经验沉淀：

| 图 | 组织内容 | 在线使用方式 |
| --- | --- | --- |
| **MG · Metadata Graph** | 知识层级、原题及其考点、前置知识关系（保留答案、企业与来源）。 | 项目题从知识种子有界扩展；八股题从领域叶子题池按目标企业优先抽样。 |
| **SG · Scene Graph** | 业务场景、场景解释、相关知识点与直接关联原题。 | 从项目业务场景切入，保留场景高相关题，再与 MG 路合并去重与重排。 |
| **TG · Trace Graph** | `intent / problem / when` 追问模式、知识点/场景挂载与真实先后顺序边 `OBSERVED_NEXT`。 | 按锚点召回历史自然触发的追问节点，供追问官结合候选人回答动态选用；删除会话时同步安全回滚。 |

一键启动默认加载[公开题库快照](backend/graph/mgkg-45033-public-v1.zip)，包含 **23,013 道题、263 个知识点、56 个场景**。快照保留来源标注，已对凭证、联系方式和个人目录做脱敏。仓库另有 24 道原创技术练习题、六道算法题和虚构示例简历。

[题库可视化 HTML](kg_browser.html)可单独下载，保存后用浏览器直接打开即可。可以按场景和知识点浏览题目、搜索及查看参考答案，也可以在当前浏览器记录收藏和掌握进度。

从旧版本更新时，在现有 `.env.local` 或 `.env` 中将 `GRAPH_RETRIEVAL_ENABLED` 改为 `true`。若配置了已经不存在的快照路径，清空 `GRAPH_SNAPSHOT_PATH` 后重跑启动脚本。已有本地快照或显式指定路径的部署可继续使用自己的数据。代码沿用 MIT 许可证，题库内容的再利用遵循各来源的授权。

<details>
<summary>使用本地题库的离线检索实验（9,000 条样本 / 24 需求 / LLM 盲评）</summary>

| 方法 | 直接相关 P@10 | 至少辅助相关 P@10 |
| --- | ---: | ---: |
| 原始标签评分组件 | 36.0% | 74.2% |
| AI 细标签平铺 | 65.2% | 88.8% |
| MG / SG 图 + 规则排序 | 64.2% | 90.8% |
| MG / SG 图 + 语义重排 | **90.2%** | **96.2%** |

</details>

---

## 快速开始

下载并解压项目，启动 Docker Desktop（或 Docker Engine + Compose v2），然后在项目根目录运行对应命令。脚本会生成本地配置和随机密钥，启动前端、后端和数据库。首次启动需要联网下载镜像和依赖，后续会使用本地缓存。

**Windows PowerShell**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\start-local.ps1
```

**macOS / Linux / WSL**

```bash
bash ./deploy/start-local.sh
```

打开 [http://127.0.0.1:8080](http://127.0.0.1:8080)，注册一个本地账号。在「模型设置」选择服务商并填入自己的 API Key，或选择「自定义接口」并填写容器可访问的 OpenAI 兼容地址与模型名。本地模型接口可留空 API Key。随后进入「新建面试」，选择「查看并使用默认简历」，即可使用示例资料开场。

若 `8080` 被占用，Windows 在命令末尾加 `-Port 8081`，macOS / Linux / WSL 使用 `JOB_HUNTER_LOCAL_PORT=8081 bash ./deploy/start-local.sh`。重复运行会复用 `.env.local` 和当前目录的 Compose 数据卷。若此前已执行 `docker compose down` 且要恢复旧项目的数据，在启动前将 `COMPOSE_PROJECT_NAME` 设为原项目名。

### 可选的 Windows 岗位工作台

已安装独立的 JobHunter 岗位服务时，用其实际目录替换命令中的示例路径。启动脚本会生成本地网关密钥，接通岗位服务后可访问 `/jobs`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-with-jobhunter.ps1 -JobHunterPath 'D:\projects\jobhunter_ai'
```

---

## 实时语音与飞书面试配置

### 1. 阿里云百炼双阶段实时语音（可选）

系统已移除所有本地语音大模型依赖（不再下载或加载 Whisper / ONNX 权重）。只需在 `.env.local` 中配置同一个百炼 API Key，即可自动开启「实时流式上屏 + 停麦 Omni 精修」：

```env
VOICE_ENABLED=true
DASHSCOPE_API_KEY=sk-你的百炼Key
# 以下为默认值，可按需覆盖
DASHSCOPE_ASR_MODEL=qwen3-asr-flash-realtime
DASHSCOPE_ASR_REFINE_MODEL=qwen3.8-omni-flash
```

重启后端后可访问 `GET http://127.0.0.1:8080/api/voice/status` 验证返回：
`{"enabled":true,"streaming":true,"provider":"dashscope","model":"qwen3-asr-flash-realtime","refine_model":"qwen3.8-omni-flash","configured":true}`。

### 2. 飞书私聊面试（本地长连接，无需公网域名）

本地编排默认已开启 `FEISHU_WS_ENABLED=true` 且配置 `PUBLIC_ORIGIN=http://127.0.0.1:8080`。按以下 4 步即可在手机/电脑飞书里直接开面：

1. **创建企业自建应用**：在 [飞书开放平台](https://open.feishu.cn/app) 创建一个**标准企业/团队组织**下的自建应用（注意：不要建在 `@豆包账号` 默认个人组织下，否则调用 `tenant_access_token` 会被平台策略返回 `21001` 拦截；可在飞书免费新建一个个人团队解决）。
2. **先填凭证启动本地长连接**：在 `.env.local` 中添加并重启 `backend`：
   ```env
   FEISHU_APP_ID=cli_你的AppID
   FEISHU_APP_SECRET=你的AppSecret
   FEISHU_WS_ENABLED=true
   ```
   确认 `GET http://127.0.0.1:8080/api/auth/feishu/config` 返回 `enabled: true`、`ws_running: true`。
3. **完成飞书后台配置并发布版本**：
   - **应用能力**：添加「机器人」；
   - **权限管理**：应用身份开通 `im:message`、`im:message:send_as_bot`、`im:message.p2p_msg:readonly`，用户身份开通 `contact:user.base:readonly`；
   - **安全设置 → 重定向 URL**：添加 `http://127.0.0.1:8080/api/auth/feishu/callback`；
   - **事件与回调**：订阅方式选 **「使用长连接接收事件」**，添加事件 **`im.message.receive_v1`**；
   - **版本管理与发布**：创建版本（如 `1.0.0`）并发布。
4. **绑定并开聊**：打开 `http://127.0.0.1:8080/feishu` 点击「绑定飞书」，绑定后在飞书工作台或搜索框找到机器人，直接私聊发 **「按默认开始」** 或 **「用最新简历面 AI Agent 研发」** 即可。

---

## 技术栈与目录结构

| 层次 | 技术与实现 |
| --- | --- |
| **前端与运营后台** | Next.js 16 (App Router / Turbopack)、React、TypeScript、Tailwind CSS、Monaco Editor |
| **后端与工作流引擎** | FastAPI、Python 3.11+、LangGraph 1.2 (`create_graph` / `turn_graph` / `finalize_subgraph`)、WebSocket / SSE |
| **图谱与知识库** | GraphRAG（MG / SG 不可变快照 + TG 在线经验图）、默认 6 道多语言算法题库与自定义覆盖 |
| **数据与断点恢复** | PostgreSQL 16、SQLAlchemy、`langgraph-checkpoint-postgres`、Redis 7 |
| **模型与多模态语音** | OpenAI 兼容接口（支持个人 Key 与用量计费）、阿里云百炼 `qwen3-asr-flash-realtime` + `qwen3.8-omni-flash`、`edge-tts` |
| **外部生态联动** | 飞书官方长连接 SDK（`lark-oapi`）+ OAuth/OpenAPI、Windows JobHunter Nginx 网关桥接 |
| **部署与判题** | Docker Compose、Nginx 1.27、GitHub Actions、Rootless Docker 隔离判题镜像 |

```text
.
├── backend/
│   ├── app/
│   │   ├── api/                 # auth / interview / voice / feishu / code / resume / admin / observability
│   │   ├── observability/       # 节点级 Trace、指标注册表与运行日志
│   │   └── services/
│   │       ├── interview_graph/ # LangGraph 建场图、回合图、终评子图与持久化 Checkpointer
│   │       ├── interviewer_engine/ # 备题、检索、追问、评分、终评与防越界守卫
│   │       └── ...              # stt / tts / feishu_* / session_deletion / resume_review / code_*
│   ├── graph/                   # 随仓公开的 GraphRAG 题库快照
│   ├── bundled/                 # 原创练习题、默认算法题库与示例简历
│   ├── data/                    # 运行时数据、上传简历、TTS 缓存与自有题库覆盖
│   └── sandbox/                 # 生产隔离判题镜像
├── frontend/
│   └── app/                     # 工作台、/jobs、/interview、/resume、/history、/growth、/feishu、/report、/admin
├── deploy/                      # Windows/Linux 本地启动、可选岗位桥接、HTTPS 与运维脚本
├── docker-compose.yml           # 生产/基础服务编排 (postgres / redis / backend / frontend / nginx)
└── start-with-jobhunter.ps1     # Windows 宿主机 JobHunter + job_hunter一键联动启动脚本
```

---

## 本地开发（不使用 Docker）

需要 Python 3.11+、Node.js 20.9+（Java / C++ / Go 算法判题需本机安装对应编译器）：

```bash
# 1. 后端
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8001

# 2. 前端（另开终端）
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

访问 [http://localhost:3000](http://localhost:3000)，前端默认请求 `http://127.0.0.1:8001`。

---

## 生产部署与构建检查

```bash
cp deploy/env.example .env
# 配置模型 Key、JWT_SECRET、POSTGRES_PASSWORD、PUBLIC_ORIGIN 及可选的百炼/飞书凭证
docker compose --profile bundled-db up -d --build
```

- 健康检查：`/api/health`、`/api/ready`；
- HTTPS 部署应在 `.env` 中将 `JOB_HUNTER_DOMAIN` 设置为已签发证书的域名，并使用 [deploy/docker-compose.https.yml](deploy/docker-compose.https.yml) 与 [deploy/nginx.https.conf](deploy/nginx.https.conf)。启用 `job_hunter-healthcheck.service` 时也要在 `/etc/job_hunter/healthcheck.env` 中设置相同域名。
- 生产算法题建议启用独立隔离判题镜像（[backend/sandbox/Dockerfile](backend/sandbox/Dockerfile) 与 [deploy/ops/setup-rootless-judge.sh](deploy/ops/setup-rootless-judge.sh)）。

常用本地校验命令：

```bash
# 前端类型检查与生产构建
cd frontend && npm run typecheck && npm run build

# 启用 GraphRAG 后校验自备快照
cd backend && python scripts/check_graph_release.py
```

> 安全提醒：`.env*`、个人简历、API Key、飞书 App Secret、网关密钥及运行时数据请勿提交到代码仓库。

---

## License

[MIT](LICENSE)
