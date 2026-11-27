from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from config import ZHIPU_API_KEY
raw_texts = [
    "平安银行（000001.SZ）在2025年度的财报中宣布，将向全体股东每10股派发现金红利人民币2.5元（含税）。本次分红方案尚需提交股东大会审议。",
    "贵州茅台（600519.SH）近期发布了2025年第三季度报告，报告显示公司营业收入同比增长15%，净利润增长18%，表现超出市场预期。",
    "宁德时代（300750.SZ）宣布与某大型汽车制造商签订了三年的电池供货合同，合同总金额高达50亿元人民币。受此消息影响，公司股价出现明显波动。",
    "平安银行于2026年1月发布了关于高管变动的公告，原行长因个人原因辞去职务，新任行长由董事会内部提拔产生。"
]
documents = [Document(page_content=text, metadata={"source": "mock_news"}) for text in raw_texts]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=60,      
    chunk_overlap=10,   
)
splits = text_splitter.split_documents(documents)
print(f"[系统] 原始文档已切分为 {len(splits)} 个文本块 (Chunks)。")
embeddings = OpenAIEmbeddings(
    model="embedding-2", 
    api_key=ZHIPU_API_KEY,
    base_url="https://open.bigmodel.cn/api/paas/v4"
)
print("[系统] 正在生成 Embedding 并写入向量数据库...")
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=embeddings,
    persist_directory="./chroma_db" 
)
print("[系统] 向量数据库构建完成。")
query = "平安银行的分红方案是什么？"
print(f"\n[系统] 用户 Query: {query}")
results = vectorstore.similarity_search(query, k=2)
print("\n[系统] 检索结果 (Top-2):")
for i, doc in enumerate(results):
    print(f"--- Chunk {i+1} ---")
    print(doc.page_content)