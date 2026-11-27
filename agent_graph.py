from typing import Annotated, TypedDict
from datetime import datetime 
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_chroma import Chroma
from config import ZHIPU_API_KEY
import requests
import time
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
llm = ChatOpenAI(
    model="glm-4-flash",  # 用更稳定的免费模型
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
vectorstore = Chroma(
    persist_directory="./chroma_db", 
    embedding_function=embeddings
)
@tool
def get_stock_prices(ts_code: str, start_date: str = "20260101", end_date: str = "20261231") -> dict:
    """
    查询指定股票在某个时间段的历史价格（K线数据）。
    参数 ts_code 必须带后缀，例如 000001.SZ。
    """
    url = f"http://127.0.0.1:5000/stocks/{ts_code}/prices"
    params = {"start": start_date, "end": end_date}
    return requests.get(url, params=params, timeout=10).json()

@tool
def sync_stock_data(codes: list[str]) -> dict:
    """
    触发数据更新任务，将最新的股票数据拉取并保存到数据库中。
    参数 codes 是股票代码列表，例如 ['sz000001']。
    """
    url = "http://127.0.0.1:5000/sync"
    payload = {"codes": codes}
    return requests.post(url, json=payload, timeout=30).json()

@tool
def search_financial_news(query: str) -> str:
    """
    当用户询问公司公告、分红、财报、新闻等非结构化文字信息时，请调用此工具。
    参数 query 是你要搜索的关键词或短句。
    """
    try:
        results = vectorstore.similarity_search(query, k=1)
        if not results:
            return "本地知识库中没有找到相关公告。"
        return results[0].page_content
    except Exception as e:
        return f"查询公告失败，原因: {str(e)}"
tools = [get_stock_prices, sync_stock_data, search_financial_news]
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
                print(f"❌ 模型请求彻底失败: {e}")
                raise e
            print(f"⚠️ 大模型节点触发限流(429)或网络异常，正在进行第 {attempt + 1} 次重试...")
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
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    print("🤖 LangGraph Agent 已启动！(输入 '退出' 结束对话)")
    
    while True:
        user_input = input("\n👨 你: ")
        if user_input == "退出":
            break
        if not user_input:
            continue
        today_str = datetime.now().strftime("%Y%m%d")
        sys_msg = SystemMessage(content=f"""
        你是一个严谨的金融数据助手。
        请特别注意：**今天是 {today_str}**！
        
        注意：
        1. 如果用户没有明确指定日期，你调用 get_stock_prices 时必须使用 start_date='20260101' 和 end_date='{today_str}'。绝对不要瞎猜过去年份的日期！
        2. 如果用户问的是文字类信息（如分红、公告、新闻），必须调用 search_financial_news 工具。
        """)
        inputs = {"messages": [sys_msg, HumanMessage(content=user_input)]}
        
        # 第一次请求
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