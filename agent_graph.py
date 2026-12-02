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
from langchain_community.tools import DuckDuckGoSearchRun # 新增：联网搜索
from config import ZHIPU_API_KEY
import requests
import time

# ==========================================
# 1. 定义图的状态
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ==========================================
# 2. 初始化大模型和向量库
# ==========================================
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

# ==========================================
# 3. 定义所有的工具
# ==========================================
@tool
def get_stock_prices(ts_code: str, start_date: str = "20260101", end_date: str = "20261231") -> str:
    """
    查询指定股票在某个时间段的历史价格（K线数据）。
    参数 ts_code 必须是6位数字加后缀，例如 000001.SZ（平安银行）或 600519.SH（贵州茅台）。
    **注意：无法查询大盘指数（如上证指数），查询大盘请使用联网搜索工具。**
    """
    # 1. 严格校验：如果大模型把上证指数传进来（比如 000001.SH），直接拦截并指引它
    if "000001.SH" in ts_code or "399" in ts_code:
        return "【工具执行失败】检测到您正在查询大盘指数。本工具只支持查个股行情，请立刻调用 search_internet 工具查询大盘走势！"
        
    url = f"http://127.0.0.1:5000/stocks/{ts_code}/prices"
    params = {"start": start_date, "end": end_date}
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        # 2. 数据为空也拦截，逼迫大模型换工具
        if not data.get("data"):
            return f"【查询失败】本地数据库没有 {ts_code} 的数据，请尝试使用 search_internet 联网搜索。"
        return str(data)
    except Exception as e:
        return f"【网络异常】接口请求失败: {e}"
@tool
def sync_stock_data(codes: list[str]) -> dict:
    """触发数据更新任务，将最新的股票数据拉取并保存到数据库中。参数 codes 是股票代码列表，例如 ['sz000001']。"""
    url = "http://127.0.0.1:5000/sync"
    payload = {"codes": codes}
    return requests.post(url, json=payload, timeout=30).json()

@tool
def search_financial_news(query: str) -> str:
    """当用户询问公司公告、分红、财报等本地已有知识库的文本信息时调用。参数 query 是搜索关键词。"""
    try:
        results = vectorstore.similarity_search(query, k=1)
        if not results:
            return "本地知识库中没有找到相关公告。"
        return results[0].page_content
    except Exception as e:
        return f"检索失败: {e}"

@tool
def search_internet(query: str) -> str:
    """当本地知识库没有相关信息，或者用户询问实时大盘、突发新闻、宏观数据时，调用此工具联网搜索全网。"""
    try:
        search = DuckDuckGoSearchRun()
        # 限制返回长度，防止Token爆炸
        return search.run(query)[:1000] 
    except Exception as e:
        return f"联网搜索失败: {e}"

@tool
def run_python_code(code: str) -> str:
    """
    当你需要进行复杂的数学计算（如算均线、涨跌幅），或者需要画折线图时，请编写一段 Python 代码并调用此工具。
    代码中不要包含 input()。如果是画图，必须使用 plt.savefig('output_chart.png') 保存图片。
    """
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, globals())
        result = output.getvalue()
        return result if result else "代码执行成功，但没有 print 输出。"
    except Exception as e:
        return f"代码执行报错: {e}"

# 把 5 个工具全部绑定给大模型！
tools = [get_stock_prices, sync_stock_data, search_financial_news, search_internet, run_python_code]
llm_with_tools = llm.bind_tools(tools)

# ==========================================
# 4. 定义图节点
# ==========================================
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

# ==========================================
# 5. 构建图
# ==========================================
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

# ==========================================
# 5.5 供评测/自动化使用的干净图
# 保留 checkpointer（便于读取状态），但去掉 interrupt，
# 让工具调用可以全自动跑通，不被 human-in-the-loop 挂起。
# ==========================================
eval_memory = MemorySaver()
eval_app = workflow.compile(checkpointer=eval_memory)

# ==========================================
# 6. 终端交互 (加强版 Prompt)
# ==========================================
if __name__ == "__main__":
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
        5. run_python_code：计算指标或画图。
        
        【极其重要】：
        - 如果用户问的是“上证指数”、“大盘”、“宏观新闻”，**绝对不要**用 get_stock_prices，必须用 search_internet！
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