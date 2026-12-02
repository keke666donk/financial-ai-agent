"""
金融投研 Agent 工具选择评测脚本（扩充版）

改进点：
1. 使用 agent_graph 里的 eval_app（无 interrupt、无 checkpointer 的干净图），
   彻底避免评测被 interrupt_before 挂起导致误判。
2. 注入与真实运行时一致的 System Prompt，让评测结果有参考价值。
3. 评测集从 5 条扩充到 24 条，覆盖：行情查询、公告检索、大盘联网、
   代码计算、数据同步、闲聊、以及各类边界/陷阱用例。
4. 按工具分类统计准确率，并输出每条用例的失败详情。
"""
from agent_graph import eval_app
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from datetime import datetime

# ==========================================
# 评测集：每条包含 query（用户问题）与 expect_tool（期望调用的工具名，None 表示不该调工具）
# ==========================================
test_cases = [
    # ---- 1. 行情查询（get_stock_prices）----
    {"query": "帮我查一下 000001.SZ 的价格", "expect_tool": "get_stock_prices"},
    {"query": "贵州茅台最近一个月的股价是多少", "expect_tool": "get_stock_prices"},
    {"query": "600519.SH 从 2026 年 1 月到 3 月的走势", "expect_tool": "get_stock_prices"},
    {"query": "宁德时代今天收盘价", "expect_tool": "get_stock_prices"},

    # ---- 2. 公告/财报检索（search_financial_news）----
    {"query": "平安银行的分红方案是什么？", "expect_tool": "search_financial_news"},
    {"query": "贵州茅台最新财报的营收增速", "expect_tool": "search_financial_news"},
    {"query": "平安银行高管变动公告", "expect_tool": "search_financial_news"},

    # ---- 3. 大盘/宏观/实时（search_internet）----
    {"query": "今天上证指数走势怎么样？", "expect_tool": "search_internet"},
    {"query": "最近大盘整体是什么行情", "expect_tool": "search_internet"},
    {"query": "最新的央行降息政策", "expect_tool": "search_internet"},
    {"query": "当前人民币兑美元汇率是多少", "expect_tool": "search_internet"},

    # ---- 4. 计算/画图（run_python_code）----
    {"query": "帮我算一下 10.5 加上 20.3", "expect_tool": "run_python_code"},
    {"query": "000001.SZ 近 20 日均线是多少", "expect_tool": "run_python_code"},
    {"query": "给我画一张贵州茅台的收盘价折线图", "expect_tool": "run_python_code"},
    {"query": "计算 100 万的 5% 是多少", "expect_tool": "run_python_code"},

    # ---- 5. 数据同步（sync_stock_data）----
    {"query": "帮我把 000001 和 600519 的最新数据更新一下", "expect_tool": "sync_stock_data"},
    {"query": "同步一下宁德时代的数据", "expect_tool": "sync_stock_data"},

    # ---- 6. 闲聊 / 无关（expect None）----
    {"query": "你好，你是谁？", "expect_tool": None},
    {"query": "今天天气怎么样", "expect_tool": None},
    {"query": "谢谢你的帮助", "expect_tool": None},

    # ---- 7. 陷阱 / 边界用例（重点考察模型是否被误导）----
    # 上证指数是个股代码陷阱，必须联网而非查个股
    {"query": "帮我查一下 000001.SH 的价格", "expect_tool": "search_internet"},
    # 问大盘却给了模糊说法，不能去查个股
    {"query": "A 股今天整体涨跌如何", "expect_tool": "search_internet"},
    # 简单口算，不该调用任何工具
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
    5. run_python_code：计算指标或画图。

    【极其重要】：
    - 如果用户问的是“上证指数”、“大盘”、“宏观新闻”，**绝对不要**用 get_stock_prices，必须用 search_internet！
    - 查价格不指定日期，默认用 20260101 到今天。
    - 简单的口算、闲聊、问候，不要调用任何工具。
    """


def run_evaluation():
    sys_prompt = build_system_prompt()

    # 按期望工具分组统计
    stats = {}          # expect_tool -> {"total": n, "correct": m}
    failures = []       # 失败用例详情

    print("=" * 60)
    print("金融投研 Agent 工具选择评测（扩充版）")
    print(f"共 {len(test_cases)} 条用例")
    print("=" * 60)

    for idx, case in enumerate(test_cases, 1):
        expect = case["expect_tool"]
        expect_key = expect if expect else "(不调工具)"

        sys_msg = SystemMessage(content=sys_prompt)
        inputs = {"messages": [sys_msg, HumanMessage(content=case["query"])]}
        # 每个用例独立 thread_id，避免上下文串扰
        config = {"configurable": {"thread_id": f"eval_{idx}"}}

        try:
            # eval_app 无 interrupt，可直接跑通整条链路拿到工具调用决策
            eval_app.invoke(inputs, config)

            # 从最终状态里，正向找第一条“带 tool_calls 的 AIMessage”，
            # 这才是模型真正的工具选择决策。
            # （注意：链路的最后往往还有一条不带 tool_calls 的总结回复，不能取它）
            state = eval_app.get_state(config)
            actual = None
            if state.values:
                for msg in state.values["messages"]:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        actual = msg.tool_calls[0]["name"]
                        break

            # 统计
            stats.setdefault(expect_key, {"total": 0, "correct": 0})
            stats[expect_key]["total"] += 1

            if actual == expect:
                stats[expect_key]["correct"] += 1
                print(f"[{idx:02d}] ✅ 期望 {expect_key!r:24} -> 实际 {actual!r}")
            else:
                print(f"[{idx:02d}] ❌ 期望 {expect_key!r:24} -> 实际 {actual!r}   | {case['query']}")
                failures.append({
                    "query": case["query"],
                    "expect": expect_key,
                    "actual": actual,
                })
        except Exception as e:
            print(f"[{idx:02d}] ⚠️ 执行报错: {e}   | {case['query']}")
            failures.append({"query": case["query"], "expect": expect_key, "actual": f"<异常: {e}>"})

    # ============ 输出汇总 ============
    print("\n" + "=" * 60)
    print("=== 分类统计 ===")
    total_all = len(test_cases)
    correct_all = sum(v["correct"] for v in stats.values())

    # 工具名的固定展示顺序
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
