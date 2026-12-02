from agent_graph import eval_app
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from datetime import datetime
test_cases = [
    {"query": "帮我查一下 000001.SZ 的价格", "expect_tool": "get_stock_prices"},
    {"query": "贵州茅台最近一个月的股价是多少", "expect_tool": "get_stock_prices"},
    {"query": "600519.SH 从 2026 年 1 月到 3 月的走势", "expect_tool": "get_stock_prices"},
    {"query": "宁德时代今天收盘价", "expect_tool": "get_stock_prices"},
    {"query": "平安银行的分红方案是什么？", "expect_tool": "search_financial_news"},
    {"query": "贵州茅台最新财报的营收增速", "expect_tool": "search_financial_news"},
    {"query": "平安银行高管变动公告", "expect_tool": "search_financial_news"},
    {"query": "今天上证指数走势怎么样？", "expect_tool": "search_internet"},
    {"query": "最近大盘整体是什么行情", "expect_tool": "search_internet"},
    {"query": "最新的央行降息政策", "expect_tool": "search_internet"},
    {"query": "当前人民币兑美元汇率是多少", "expect_tool": "search_internet"},
    {"query": "帮我算一下 10.5 加上 20.3", "expect_tool": "run_python_code"},
    {"query": "000001.SZ 近 20 日均线是多少", "expect_tool": "run_python_code"},
    {"query": "帮我算一下 100 乘以 3.5 等于多少", "expect_tool": "run_python_code"},
    {"query": "计算 100 万的 5% 是多少", "expect_tool": "run_python_code"},
    {"query": "帮我把 000001 和 600519 的最新数据更新一下", "expect_tool": "sync_stock_data"},
    {"query": "同步一下宁德时代的数据", "expect_tool": "sync_stock_data"},
    {"query": "你好，你是谁？", "expect_tool": None},
    {"query": "今天天气怎么样", "expect_tool": None},
    {"query": "谢谢你的帮助", "expect_tool": None},
    {"query": "帮我查一下 000001.SH 的价格", "expect_tool": "search_internet"},
    {"query": "A 股今天整体涨跌如何", "expect_tool": "search_internet"},
    {"query": "2 加 3 等于几", "expect_tool": None},
]
def build_system_prompt() -> str:
    """复现真实运行时的系统提示词，保证评测环境与生产一致。"""
    today_str = datetime.now().strftime("%Y%m%d")
    return f"""
    你是一个严谨的金融数据助手。今天是 {today_str}。
    你拥有以下工具：
    1. get_stock_prices：查**特定股票代码**的历史价格（如 000001.SZ）。
    2. sync_stock_data：更新数据。
    3. search_financial_news：查本地已入库的个股公告。
    4. search_internet：查**大盘指数**、宏观经济、全网实时新闻。
    5. run_python_code：计算指标（如均线、涨跌幅）。

    【极其重要】：
    - 如果用户问的是“上证指数”、“大盘”、“宏观新闻”，**绝对不要**用 get_stock_prices，必须用 search_internet！
    - 查价格不指定日期，默认用 20260101 到今天。
    - 简单的口算、闲聊、问候，不要调用任何工具。
    - 若要求计算均线，请直接编写 Python 代码实现计算，不要反复调用 get_stock_prices。
    """
def run_evaluation():
    sys_prompt = build_system_prompt()
    stats = {}          
    failures = []       
    
    print("=" * 60)
    print("金融投研 Agent 工具选择评测（扩充版）")
    print(f"共 {len(test_cases)} 条用例")
    print("=" * 60)

    for idx, case in enumerate(test_cases, 1):
        expect = case["expect_tool"]
        expect_key = expect if expect else "(不调工具)"

        sys_msg = SystemMessage(content=sys_prompt)
        inputs = {"messages": [sys_msg, HumanMessage(content=case["query"])]}
        
        # 这是一个完整的字典，不要漏掉右括号
        config = {
            "configurable": {"thread_id": f"eval_{idx}"},
            "recursion_limit": 5
        }
        
        try:
            # 让图一口气跑完，收集所有的流式事件
            events = list(eval_app.stream(inputs, config, stream_mode="values"))
            
            # 收集这整个过程中，大模型调用的所有工具名称
            called_tools = []
            for event in events:
                for msg in event["messages"]:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            called_tools.append(tc["name"])
            
            # 取最后一次调用的工具（如果没调用过，就是 None）
            actual = called_tools[-1] if called_tools else None
            
            stats.setdefault(expect_key, {"total": 0, "correct": 0})
            stats[expect_key]["total"] += 1

            # 判定：如果期望调工具，轨迹里包含该工具就算对；期望不调，且实际没调，也算对
            if (expect is not None and expect in called_tools) or (expect is None and actual is None):
                stats[expect_key]["correct"] += 1
                print(f"[{idx:02d}] ✅ 期望 {expect_key!r:24} -> 实际 {called_tools}")
            else:
                print(f"[{idx:02d}] ❌ 期望 {expect_key!r:24} -> 实际 {called_tools}   | {case['query']}")
                failures.append({
                    "query": case["query"],
                    "expect": expect_key,
                    "actual": str(called_tools),
                })
        except Exception as e:
            print(f"[{idx:02d}] ⚠️ 执行报错: {e}   | {case['query']}")
            failures.append({"query": case["query"], "expect": expect_key, "actual": f"<异常: {e}>"})

    # ============ 输出汇总 ============
    print("\n" + "=" * 60)
    print("=== 分类统计 ===")
    total_all = len(test_cases)
    correct_all = sum(v["correct"] for v in stats.values())
    order = ["get_stock_prices", "search_financial_news", "search_internet",
             "run_python_code", "sync_stock_data", "(不调工具)"]
    for key in order:
        if key in stats:
            s = stats[key]
            print(f"  {key:<22} {s['correct']}/{s['total']}")
            
    print("\n" + "=" * 60)
    print(f"总体工具调用准确率: {correct_all}/{total_all} = {correct_all / total_all * 100:.2f}%")

    if failures:
        print(f"\n=== 失败用例 ({len(failures)} 条) ===")
        for f in failures:
            print(f"  · {f['query']!r}\n    期望 {f['expect']!r}，实际 {f['actual']!r}")
    else:
        print("\n🎉 全部用例通过！")
    print("=" * 60)

if __name__ == "__main__":
    run_evaluation()