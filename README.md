# 📈 金融数据智能投研 Agent (Financial AI Agent)

一个基于 **Flask + SQLAlchemy + LangGraph + 大语言模型 (LLM)** 构建的企业级金融数据查询与智能分析智能体。本项目采用分层架构设计，实现了从结构化数据查询、非结构化文本 RAG 检索，到多步任务规划与安全拦截的完整闭环。

## 🚀 核心特性

- **Agent 智能编排 (LangGraph)**：摒弃传统的线性脚本，采用状态机（State Graph）架构，支持大模型多步任务推理、上下文多轮对话记忆。
- **RAG 检索增强 (Chroma DB)**：将长篇公告/新闻文本切片并向量化（Embedding），通过相似度检索喂给大模型，彻底解决大模型在垂直领域的“幻觉”问题。
- **安全合规拦截 (Human-in-the-loop)**：利用 LangGraph 的 `interrupt_before` 机制，在 Agent 调用敏感外部工具前强制挂起，必须经由人工终端输入 `y` 审批后才会放行，保障业务安全。
- **动态时间感知**：通过系统级 Prompt 动态注入真实时间，彻底杜绝大模型在查询时“瞎编历史日期”的通病。
- **企业级高可用后端**：
  - 底层使用 SQLAlchemy 连接池，配合 `scoped_session` 保证多线程安全。
  - 自带 429 限流退避重试机制与全局异常拦截（404/500）。
  - 严格的正则表达式参数校验，防止非法注入。

## 🏗️ 项目架构

本项目采用标准的**三层分离 + 智能体驱动**架构：

- **接口层 (`app.py` / `routes/`)**：基于 Flask 提供 RESTful API，负责参数校验、路由分发与全局错误兜底。
- **业务层 (`services/`)**：封装核心业务逻辑。`stock_service` 负责数据查询；`sync_service` 负责增量数据拉取、清洗与防封禁限流；`search_service` 负责向量检索。
- **数据层 (`db.py`)**：基于 SQLAlchemy 管理 SQLite 数据库，统一引擎与连接池。
- **智能体层 (`agent_graph.py`)**：基于 LangGraph 构建 Agent 核心大脑，负责绑定工具（Tools）、解析意图、执行多步规划与安全拦截。

## 📂 目录结构

```text
├── app.py                 # Flask 应用入口（注册蓝图、全局异常拦截）
├── agent_graph.py         # LangGraph Agent 状态机主控文件
├── config.py              # 敏感配置（API Key，已被 .gitignore 屏蔽）
├── db.py                  # SQLAlchemy 引擎与线程安全 Session
├── database_v2.db         # SQLite 数据库
├── chroma_db/             # Chroma 向量数据库持久化目录
├── routes/
│   └── stock.py           # 股票接口路由（/prices 查数据，/sync 同步数据）
├── services/
│   ├── stock_service.py   # 查库逻辑
│   └── sync_service.py    # 数据抓取与入库逻辑
├── requirements.txt       # 依赖清单
└── scratch/               # 草稿与测试脚本目录