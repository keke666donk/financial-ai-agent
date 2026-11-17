from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage,SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from config import ZHIPU_API_KEY
from langgraph.checkpoint.memory import MemorySaver
import requests
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
llm = ChatOpenAI(
    model="glm-4.7-flash",
    api_key=ZHIPU_API_KEY,
    base_url="https://open.bigmodel.cn/api/paas/v4",
    temperature=0
)
@tool
def get_stock_prices(ts_code: str, start_date: str = "20260101", end_date: str = "20261231") -> dict:
    """
    查询指定股票在某个时间段的历史价格（K线数据）。
    参数 ts_code 必须带后缀，例如 000001.SZ。
    """
    url = f"http://127.0.0.1:5000/stocks/{ts_code}/prices"
    params = {"start": start_date, "end": end_date}
    return requests.get(url, params=params).json()
@tool
def sync_stock_data(codes: list[str]) -> dict:
    """
    触发数据更新任务，将最新的股票数据拉取并保存到数据库中。
    参数 codes 是股票代码列表，例如 ['sz000001']。
    """
    url = "http://127.0.0.1:5000/sync"
    payload = {"codes": codes}
    return requests.post(url, json=payload).json()
tools = [get_stock_prices, sync_stock_data]
llm_with_tools = llm.bind_tools(tools)
def call_model(state: AgentState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}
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
            
        inputs = {"messages": [HumanMessage(content=user_input)]}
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