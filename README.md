# 医疗器械智能助手

基于 RAG（检索增强生成）技术的医疗器械领域智能问答系统。

## 项目结构

```
subject/
├── agent/                    # 智能体模块
│   └── tools/               # Agent 工具集
│       ├── medical_tools.py # 医疗相关工具
│       └── middleware.py    # 中间件工具
│
├── config/                   # 配置文件目录
│   ├── agent.yml           # Agent 配置
│   ├── chroma.yml          # 向量数据库配置
│   ├── prompts.yml         # 提示词路径配置
│   └── rag.yml             # RAG 系统配置
│
├── data/                     # 数据目录
│   ├── chroma_db/           # Chroma 向量数据库存储
│   ├── raw/                 # 原始知识库文件
│   └── chroma_db_md5.txt    # 文件 MD5 去重记录
│
├── logs/                     # 日志文件
│   └── agent_*.log          # Agent 运行日志
│
├── model/                    # 模型模块
│   ├── factory.py          # 模型工厂（支持多提供商）
│   └── rerank.py           # 重排序模型
│
├── prompts/                  # 提示词模板
│   ├── main_prompt.txt           # 主提示词
│   ├── classification_prompt.txt # 分类提示词
│   ├── compliance_prompt.txt     # 合规提示词
│   ├── rag_classification_prompt.txt # RAG分类提示词
│   ├── rag_summarize.txt         # RAG摘要提示词
│   └── report_prompt.txt          # 报告生成提示词
│
├── rag/                      # RAG 检索模块
│   ├── vector_store.py     # 向量存储服务（Chroma）
│   ├── bm25_retriever.py   # BM25 检索器
│   └── rag_classification.py # RAG 分类
│
├── utils/                    # 工具类
│   ├── config_handler.py   # 配置加载器
│   ├── file_handler.py     # 文件处理器
│   ├── logger_handler.py   # 日志处理器
│   ├── path_tool.py        # 路径工具
│   └── prompt_loader.py    # 提示词加载器
│
├── .env                     # 环境变量（需自行配置）
├── .env.example             # 环境变量示例
└── README.md                # 项目说明文档
```

## 核心功能

### 1. 混合检索系统
- **向量检索**：基于语义相似度的向量搜索
- **BM25 检索**：基于关键词的精确匹配
- **重排序**：使用 Rerank 模型优化检索结果排序

### 2. 多模型支持
支持以下模型提供商：
- 通义千问（Tongyi）
- OpenAI
- 硅基流动（SiliconFlow）
- Ollama
- 智谱 AI（ZhipuAI）

### 3. 知识库管理
- 支持多种文件格式：PDF、TXT、CSV
- 自动文档切分和向量化
- MD5 去重机制，避免重复加载
- 批量处理，支持大规模文档

### 4. 智能问答
- 医疗器械领域专业问答
- 支持分类、合规检查、报告生成等多种任务
- 基于 Agent 框架的工具调用能力


```

## 配置说明

### Chroma 向量数据库配置 (`config/chroma.yml`)

```yaml
collection_name: medical_knowledge
persist_directory: data/chroma_db
data_path: data/raw
allow_knowledge_file_type:
  - pdf
  - txt
  - csv
chunk_size: 500
chunk_overlap: 50
separators:
  - "\n\n"
  - "\n"
  - " "
  - ""
k: 4
enable_hybrid_search: true
bm25_k: 4
md5_hex_store: data/chroma_db_md5.txt
```

### RAG 系统配置 (`config/rag.yml`)

```yaml
chat_model:
  provider: tongyi
  model_name: qwen-flash-character
  temperature: 0.1

embedding_model:
  provider: siliconflow
  model_name: BAAI/bge-m3

rerank_model:
  enabled: true
  provider: siliconflow
  model_name: BAAI/bge-reranker-v2-m3
  top_n: 4
```


## 主要模块说明

### [VectorStoreService](rag/vector_store.py#L18)
向量数据库服务类，负责文档加载、切分、向量化存储和混合检索。

### [ModelFactory](model/factory.py#L26)
模型工厂类，支持多种模型提供商的统一接口。

### [BM25Retriever](rag/bm25_retriever.py)
BM25 检索器，提供基于关键词的精确匹配检索。

### [ConfigHandler](utils/config_handler.py)
配置加载器，统一管理 YAML 配置文件和环境变量。

## 注意事项

1. **API Key 安全**：不要将 `.env` 文件提交到版本控制系统
2. **模型选择**：根据实际需求选择合适的模型，注意 API 调用成本
3. **知识库更新**：修改知识库文件后，需要重新运行加载脚本
4. **日志管理**：定期清理 `logs/` 目录下的旧日志文件

## 许可证

本项目仅供学习和研究使用。
