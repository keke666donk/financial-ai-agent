from typing import Annotated, TypedDict
from datetime import datetime
import io
import contextlib
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun  # 联网搜索
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from config import ZHIPU_API_KEY
import requests
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=ZHIPU_API_KEY,
    base_url="https://open.bigmodel.cn/api/paas/v4",
    temperature=0,
    max_retries=3
)
embeddings = OpenAIEmbeddings(
    model="embedding-3",
    api_key=ZHIPU_API_KEY,
    base_url="https://open.bigmodel.cn/api/paas/v4"
)
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
)
def build_vectorstore(docs_dir: str = "./docs"):
    """把 docs_dir 目录下的 .txt 文档：切分 → 增强 → 入库。返回入库的 chunk 数量。"""
    if not os.path.exists(docs_dir):
        print(f"⚠️ 目录 {docs_dir} 不存在，跳过建库。")
        return 0

    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    if not docs:
        print(f"⚠️ {docs_dir} 下没有 .txt 文档，跳过建库。")
        return 0
    print(f"✅ 加载了 {len(docs)} 篇文档")
    chunks = text_splitter.split_documents(docs)
    print(f"✅ 切分成了 {len(chunks)} 个 chunk")
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
        c.metadata["source"] = c.metadata.get("source", "unknown")
    vectorstore.add_documents(chunks)
    print(f"✅ 已入库 {len(chunks)} 个 chunk")
    return len(chunks)
@tool
def get_stock_prices(ts_code: str, start_date: str = "20260101", end_date: str = "20261231") -> str:
    """
    查询指定股票在某个时间段的历史价格（K线数据）。
    参数 ts_code 必须是6位数字加后缀，例如 000001.SZ（平安银行）或 600519.SH（贵州茅台）。
    **注意：无法查询大盘指数（如上证指数），查询大盘请使用联网搜索工具。**
    """
    if "000001.SH" in ts_code or "399" in ts_code:
        return "【工具执行失败】检测到您正在查询大盘指数。本工具只支持查个股行情，请立刻调用 search_internet 工具查询大盘走势！"
    url = f"http://127.0.0.1:5000/stocks/{ts_code}/prices"
    params = {"start": start_date, "end": end_date}
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        if not data.get("data"):
            return f"【查询失败】本地数据库没有 {ts_code} 的数据，请尝试使用 search_internet 联网搜索。"
        return str(data)
    except Exception as e:
        return f"【网络异常】接口请求失败: {e}"
@tool
def sync_stock_data(codes: str) -> dict:
    """触发数据更新任务，参数 codes 是逗号分隔的股票代码字符串，例如 'sz000001,sh600519'。"""
    url = "http://127.0.0.1:5000/sync"
    payload = {"codes": codes.split(",")}
    return requests.post(url, json=payload, timeout=30).json()
@tool
def search_financial_news(query: str) -> str:
    """当用户询问公司公告、分红、财报等本地已有知识库的文本信息时调用。参数 query 是搜索关键词。"""
    try:
        results = vectorstore.similarity_search(query, k=3)
        if not results:
            return "本地知识库中没有找到相关公告。"

        # ① 检索内容增强：拼接多条 + 标注来源
        context_parts = []
        for i, r in enumerate(results, 1):
            source = r.metadata.get("source", "unknown")
            context_parts.append(f"[资料{i} · 来源:{source}]\n{r.page_content}")
        context = "\n\n".join(context_parts)

        # ② 提示词增强：显式的约束性指令，让模型「带着资料、守规矩」回答
        prompt = f"""你是严谨的金融数据助手。以下是本地知识库检索到的相关资料：

<资料>
{context}
</资料>

请严格基于以上资料回答用户问题，并遵守以下规则：
1. 只能使用上面资料中的信息作答，不要编造资料里没有的数据或结论。
2. 如果资料不足以回答，明确说明"本地知识库信息不足"，并建议用户联网查询。
3. 回答时引用资料的来源，方便用户溯源。
4. 用简洁的中文回答。

用户问题：{query}
"""
        return prompt
    except Exception as e:
        return f"检索失败: {e}"


@tool
def search_internet(query: str) -> str:
    """当本地知识库没有相关信息，或者用户询问实时大盘、突发新闻、宏观数据时，调用此工具联网搜索全网。"""
    try:
        search = DuckDuckGoSearchRun()
        return search.run(query)[:1000]
    except Exception as e:
        return f"联网搜索失败: {e}"


@tool
def run_python_code(code: str) -> str:
    """
    当你需要进行复杂的数学计算，或者需要画折线图时，请编写一段 Python 代码并调用此工具。
    注意：代码中不要包含 input()。
    【极其重要】：如果是画图，绝对不允许使用 plt.show()！必须使用 plt.savefig('output_chart.png') 将图片保存到本地。
    """
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, globals())
        result = output.getvalue()
        return result if result else "代码执行成功，但没有 print 输出。"
    except Exception as e:
        return f"代码执行报错: {e}"


tools = [get_stock_prices, sync_stock_data, search_financial_news, search_internet, run_python_code]
llm_with_tools = llm.bind_tools(tools)


def call_model(state: AgentState):
    messages = state["messages"]
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            print(f"⚠️ 触发限流，正在第 {attempt + 1} 次重试...")
            time.sleep(3)


tool_node = ToolNode(tools)

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["tools"]
)
eval_memory = MemorySaver()
eval_app = workflow.compile(checkpointer=eval_memory)
if __name__ == "__main__":
    build_vectorstore("./docs")
    config = {"configurable": {"thread_id": "1"}}
    print("🤖 高级金融投研 Agent 已启动！(输入 '退出' 结束对话)")

    while True:
        user_input = input("\n👨 你: ")
        if user_input == "退出":
            break
        if not user_input:
            continue
        today_str = datetime.now().strftime("%Y%m%d")
        sys_msg = SystemMessage(content=f"""
        你是一个严谨的金融数据助手。今天是 {today_str}。
        你拥有以下工具：
        1. get_stock_prices：查**特定股票代码**的历史价格（如 000001.SZ）。
        2. sync_stock_data：更新数据。
        3. search_financial_news：查本地已入库的个股公告。
        4. search_internet：查**大盘指数**、宏观经济、全网实时新闻。
        5. run_python_code：计算指标（如均线、涨跌幅）或画折线图。

        【极其重要】：
        - 如果用户问的是"上证指数"、"大盘"、"宏观新闻"，**绝对不要**用 get_stock_prices，必须用 search_internet！
        - 如果用户要查具体某只股票的行情（如查宁德时代），**必须**先调用 get_stock_prices。如果本地查不到，工具会报错，你再去调用 search_internet。
        - 如果需要计算均线、涨跌幅、画图，直接使用 run_python_code 写 Python 代码算，**不需要**先调 get_stock_prices，你可以自己在代码里写模拟数据来测试算法。
        - 如果用户问与金融无关的问题（如"今天天气"），请直接回答"我只负责金融数据"，绝对不要调用任何工具。
        - 查价格不指定日期，默认用 20260101 到今天。
        """)
        inputs = {"messages": [sys_msg, HumanMessage(content=user_input)]}

        for event in app.stream(inputs, config, stream_mode="values"):
            last_message = event["messages"][-1]
            if last_message.type == "ai" and last_message.tool_calls:
                for tc in last_message.tool_calls:
                    print(f"\n[系统] 大模型想调用工具: {tc['name']}")
                    print(f"[系统] 传入参数: {tc['args']}")

        state = app.get_state(config)
        if state.next and "tools" in state.next:
            print("\n⚠️ 【安全拦截】大模型想要执行危险操作！")
            approval = input("👉 是否允许执行？(输入 y 允许，其他键拒绝): ")

            if approval.lower() == 'y':
                print("✅ 已授权，继续执行工具...")
                for event in app.stream(None, config, stream_mode="values"):
                    last_message = event["messages"][-1]
                    if last_message.type == "ai" and last_message.content:
                        print(f"\n🤖 AI: {last_message.content}")
            else:
                print("❌ 已拒绝。操作已取消。")
        else:
            for event in app.stream(None, config, stream_mode="values"):
                last_message = event["messages"][-1]
                if last_message.type == "ai" and last_message.content:
                    print(f"\n🤖 AI: {last_message.content}")
