"""
保險文件攝取模組

負責解析「海外旅行不便險條款.pdf」、依條文正則切割，
並將結構化資料持久化至 ChromaDB 向量資料庫。

策略：One Article = One Chunk
切割正則：r"第[一二三四五六七八九十百零\\d]+條"
治理：若 ./chroma_db 已存在，跳過攝取（冪等性保障）
"""

import os
import re
import sys
from pathlib import Path

import chromadb
import pypdf
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

# 載入 .env 環境變數
load_dotenv()

# ── 系統常數 ──────────────────────────────────────────────────────────
PDF_PATH        = "海外旅行不便險條款.pdf"
CHROMA_DIR      = "./chroma_db"
COLLECTION_NAME = "insurance_articles"
# 使用多語言句向量模型（支援繁體中文）
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
# 條文切割正則：匹配「第X條」（中文數字 + 阿拉伯數字）
ARTICLE_PATTERN = r"(?m)^\s*(第[一二三四五六七八九十百零\d]+條)\s+"
BATCH_SIZE      = 100   # ChromaDB 批次寫入大小


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    從 PDF 檔案逐頁提取全文。

    參數：
        pdf_path: PDF 檔案的絕對或相對路徑

    回傳：
        合併所有頁面後的完整文字字串

    例外：
        FileNotFoundError: 若 PDF 檔案不存在
    """
    if not Path(pdf_path).exists():
        raise FileNotFoundError(
            f"找不到 PDF 檔案：{pdf_path}\n"
            f"請將「海外旅行不便險條款.pdf」放至專案根目錄。"
        )

    reader = pypdf.PdfReader(pdf_path)
    pages = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append(text)
        else:
            print(f"  [警告] 第 {page_num + 1} 頁無法提取文字，已跳過。")

    full_text = "\n".join(pages)
    print(f"[攝取] PDF 解析完成：{len(reader.pages)} 頁，共 {len(full_text):,} 字元")
    return full_text


def split_into_articles(text: str) -> list[dict]:
    """
    依「第X條」正則將全文切割為獨立條文塊。

    每個條文從條文標題開始，至下一條文標題前結束，
    保留條文的完整原文（包含子款項、表格、附註）。
    """
    matches = list(re.finditer(ARTICLE_PATTERN, text))

    if not matches:
        print("[警告] 未匹配到任何條文，請確認 PDF 格式。")
        return []

    articles = []
    for i, match in enumerate(matches):
        start = match.start()
        # 下一條文開始位置即為本條文的結束邊界
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        content = text[start:end].strip()
        if not content:
            continue

        # 使用 group(1) 提取括號內乾淨的「第X條」，避免把行首空白或行尾空白存入資料庫
        article_id = match.group(1)

        articles.append({
            "article_id"  : article_id,
            "content"     : content,
            "chunk_index" : i,
        })

    print(f"[攝取] 條文切割完成：共 {len(articles)} 個條文")
    return articles


def get_embedding_function() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    """
    建立多語言句向量嵌入函數。

    使用 paraphrase-multilingual-MiniLM-L12-v2 模型，
    支援繁體中文、英文等 50+ 語言。

    回傳：
        ChromaDB 相容的嵌入函數實例
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def ingest(pdf_path: str = PDF_PATH, force: bool = False) -> chromadb.Collection:
    """
    主攝取流程：PDF 解析 → 條文切割 → ChromaDB 持久化。

    治理規則：
    - 若 ./chroma_db 已存在且 force=False，跳過攝取直接返回現有集合
    - 支援 force=True 強制重建（用於資料更新）
    - 批次寫入確保大型文件處理穩定性

    參數：
        pdf_path: PDF 檔案路徑（預設為 PDF_PATH 常數）
        force   : 是否強制重新攝取（預設 False）

    回傳：
        已初始化的 ChromaDB Collection 實例
    """
    ef = get_embedding_function()

    # ── 若資料庫已存在，跳過攝取（冪等性保障）──────────────────────────
    if Path(CHROMA_DIR).exists() and not force:
        print(f"[攝取] ChromaDB 已存在於 {CHROMA_DIR}，跳過攝取流程。")
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        try:
            collection = client.get_collection(COLLECTION_NAME, embedding_function=ef)
            print(f"[攝取] 已載入集合「{COLLECTION_NAME}」，共 {collection.count()} 筆條文。")
            return collection
        except Exception:
            print("[攝取] 集合不存在，將重新建立...")

    print(f"[攝取] 開始解析 PDF：{pdf_path}")

    # ── 步驟 1：提取 PDF 全文 ────────────────────────────────────────
    text = extract_text_from_pdf(pdf_path)

    # ── 步驟 2：條文切割 ─────────────────────────────────────────────
    articles = split_into_articles(text)
    if not articles:
        raise ValueError("條文切割失敗，無法繼續攝取流程。")

    # ── 步驟 3：初始化 ChromaDB ──────────────────────────────────────
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 若集合已存在則先清除（確保資料一致性）
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"[攝取] 已清除舊集合：{COLLECTION_NAME}")
    except Exception:
        pass

    # 使用 cosine 相似度空間建立集合
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    # ── 步驟 4：批次寫入 ─────────────────────────────────────────────
    for batch_start in range(0, len(articles), BATCH_SIZE):
        batch = articles[batch_start : batch_start + BATCH_SIZE]
        collection.add(
            documents=[a["content"] for a in batch],
            metadatas=[
                {"article_id": a["article_id"], "chunk_index": a["chunk_index"]}
                for a in batch
            ],
            ids=[f"article_{a['chunk_index']:04d}" for a in batch],
        )

    print(f"[攝取] 成功寫入 {collection.count()} 筆條文至 ChromaDB：{CHROMA_DIR}")
    return collection


if __name__ == "__main__":
    # 命令列支援 --force 旗標強制重新攝取
    force_flag = "--force" in sys.argv
    ingest(force=force_flag)
