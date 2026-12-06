# 掌柜智库

掌柜智库是一个面向商品说明书和技术资料的 RAG（Retrieval-Augmented Generation，检索增强生成）知识库问答系统。

用户可以上传 PDF 或 Markdown 文档，系统会自动完成文档解析、图片处理、语义切分、商品名称识别、向量化和 Milvus 入库；提问时，系统通过多路检索获取相关资料，再结合历史对话和大语言模型生成答案。

## 核心能力

- 支持 PDF、Markdown 文档导入
- 使用 MinerU 将 PDF 转换为 Markdown
- 处理文档图片，并通过视觉模型生成图片描述
- 基于 Markdown 标题和语义边界进行文档切分
- 自动识别商品名称，并支持商品型号确认
- 使用 BGE-M3 生成稠密向量和稀疏向量
- 基于 Milvus 的混合向量检索
- HyDE（假设性文档嵌入）检索
- 通过 RRF 融合多路检索结果
- 使用 BGE Reranker 重排并过滤低相关内容
- 通过 MCP 搜索补充外部资料
- 支持同步问答和 SSE 流式输出
- 使用 MongoDB 保存会话历史
- 使用 MinIO 保存文档图片等对象资源

## 系统流程

### 文档导入

```text
上传文件
   ↓
文件类型判断
   ↓
PDF 转 Markdown / Markdown 直接处理
   ↓
图片处理与对象存储
   ↓
Markdown 文档切分
   ↓
商品名称识别
   ↓
BGE-M3 向量化
   ↓
写入 Milvus
```

### 知识查询

```text
用户提问
   ↓
商品名称确认与问题重写
   ↓
┌────────────────┬────────────────┬────────────────┐
│ Milvus 混合检索 │ HyDE 检索      │ MCP 联网搜索   │
└────────────────┴────────────────┴────────────────┘
   ↓
RRF 融合
   ↓
BGE Reranker 重排
   ↓
大语言模型生成答案
   ↓
保存会话历史并返回结果
```

## 技术栈

| 类别 | 技术 |
| --- | --- |
| Web 服务 | FastAPI、Uvicorn、SSE |
| 工作流编排 | LangGraph |
| 大语言模型 | Qwen3.5（通过兼容接口调用） |
| 向量模型 | BGE-M3 |
| 重排序模型 | BGE Reranker Large |
| 向量数据库 | Milvus |
| 文件/图片存储 | MinIO |
| 会话存储 | MongoDB |
| PDF 解析 | MinerU |
| 运行环境 | Python 3.10+，可选 CUDA |

## 项目结构

```text
.
├── knowledge/
│   ├── api/                    # 导入和查询接口
│   ├── core/                   # 依赖注入、路径和基础配置
│   ├── front/                  # 对话页和文档导入页
│   ├── processor/
│   │   ├── import_process/     # 文档导入 LangGraph 流程
│   │   └── query_process/      # 知识查询 LangGraph 流程
│   ├── prompt/                 # 提示词
│   ├── schema/                 # 请求和响应模型
│   ├── services/               # 文件导入和查询服务
│   └── utils/                  # 向量、Milvus、MongoDB、SSE 等工具
├── data_train.json             # 训练数据
├── data_test.json              # 测试数据
├── dataset_info.json           # 数据集信息
└── README.md
```

## 环境准备

建议使用 Python 3.10 或更高版本，并准备以下外部服务：

- Milvus
- MongoDB
- MinIO
- Qwen3.5 大语言模型接口（兼容 OpenAI 协议）
- 本地 BGE-M3 embedding 模型
- 本地 BGE Reranker 模型

安装 Python 依赖：

```bash
cd knowledge
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## 环境变量

复制配置模板并填写自己的模型和基础设施连接信息：

```bash
copy knowledge\.env.example knowledge\.env
```

在 `knowledge/.env` 中至少需要配置以下变量：

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_API_BASE=https://your-compatible-endpoint/v1
LLM_DEFAULT_MODEL=qwen3.5
VL_MODEL=qwen3.5
ITEM_MODEL=qwen3.5

BGE_M3_PATH=/path/to/bge-m3
BGE_RERANKER_LARGE=/path/to/bge-reranker-large
BGE_DEVICE=cuda
BGE_FP16=true
```

Milvus、MongoDB、MinIO 以及 MCP 搜索服务的连接配置，也需要根据 `knowledge/core`、`knowledge/utils` 和相关服务代码补充到 `.env` 中。请勿将真实密钥提交到 GitHub。

> 注意：仓库中的 `.env` 只用于本地运行，已通过 `.gitignore` 排除。公开仓库前请确认 Git 历史中没有出现过 API Key、数据库密码或内网地址；如果曾经提交过真实密钥，应立即撤销并重新生成，单纯删除当前文件不足以清除 Git 历史。

## 启动服务

在项目根目录执行：

```bash
# 文档导入服务，默认端口 8000
python -m knowledge.api.import_router

# 知识查询服务，默认端口 8001
python -m knowledge.api.query_router
```

启动后可访问：

- 导入页面：`http://localhost:8000/import`
- 查询页面：`http://localhost:8001/chat`
- 查询接口文档：`http://localhost:8001/docs`
- 导入接口文档：`http://localhost:8000/docs`

## 主要接口

### 导入服务（8000）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/import` | 打开文档导入页面 |
| POST | `/upload` | 上传 PDF 或 Markdown 文件 |
| GET | `/status/{task_id}` | 查询文档导入任务状态 |

### 查询服务（8001）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/chat` | 打开知识问答页面 |
| POST | `/query` | 发起知识库查询，可选择流式或非流式 |
| GET | `/stream/{task_id}` | 获取 SSE 流式结果 |
| GET | `/history/{session_id}` | 查询会话历史 |
| DELETE | `/history/{session_id}` | 清空会话历史 |

## 查询示例

非流式请求示例：

```bash
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query":"RS-12 数字万用表如何测量直流电压？","is_stream":false}'
```

流式查询时，将 `is_stream` 设置为 `true`。接口会先返回 `task_id`，再通过 `GET /stream/{task_id}` 接收处理状态和答案内容。

## 开发说明

项目使用 LangGraph 将导入和查询过程拆分为多个可观察、可扩展的节点。核心流程代码位于：

- `knowledge/processor/import_process/main_graph.py`
- `knowledge/processor/query_process/main_graph.py`

当前仓库主要面向学习、项目演示和 RAG 流程研究。生产部署前建议进一步完善鉴权、配置管理、异常监控、任务队列、文件类型校验、接口限流和敏感信息保护。

## 公开仓库清单

首次发布到 GitHub 前，建议确认：

- 已提交 `README.md`、`knowledge/.env.example` 和 `.gitignore`
- 未提交 `knowledge/.env`、模型文件、临时上传文件和日志
- 已准备 Milvus、MongoDB、MinIO 以及模型服务
- 已将 README 中的示例地址替换为项目实际部署地址（如有）
- 已补充项目许可证、贡献方式和 Issue/联系方式

## 许可证

本项目暂未声明开源许可证。如需公开发布，请根据项目使用的模型、数据和第三方服务补充合适的许可证及相关声明。
