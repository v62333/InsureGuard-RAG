"""
混合式檢索模組

實作三層檢索管線：
  1. BM25 關鍵字搜尋   — rank_bm25（字級別中文分詞）
  2. 向量語意搜尋      — ChromaDB cosine 相似度
  3. RRF 融合排序      — score = 1 / (k + rank)
  4. Claude 重新排序   — 使用 claude-sonnet-4-6 精選 Top-5

設計原則：純 Python 實作，不依賴 LangChain。
"""

import json
import os
import re
from pathlib import Path

import anthropic
import chromadb
import numpy as np
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

# 載入 .env 環境變數
load_dotenv()

# ── 系統常數 ──────────────────────────────────────────────────────────
CHROMA_DIR      = "./chroma_db"
COLLECTION_NAME = "insurance_articles"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
RRF_K           = 60    # RRF 平滑常數（Robertson 2009 建議值）
RERANK_MODEL    = "claude-sonnet-4-6"


def tokenize_chinese(text: str) -> list[str]:
    """
    中文文本字級別切割（用於 BM25 索引）。

    策略：移除空白後逐字拆分，保留數字、英文、中文標點。
    此方式對保險條款中的術語（如「不保事項」）有良好匹配效果。

    參數：
        text: 輸入文字

    回傳：
        字元列表（BM25 tokenized corpus 格式）
    """
    # 保留中文字、英數字、常用標點；移除換行與多餘空白
    cleaned = re.sub(r"\s+", "", text)
    return list(cleaned)


class HybridRetriever:
    """
    混合式檢索器

    整合 BM25 關鍵字搜尋與向量語意搜尋，
    透過 RRF 融合後由 Claude 進行精準重排。

    使用方式：
        retriever = HybridRetriever()
        results = retriever.retrieve("班機延誤的理賠條件", top_k=5)
    """

    def __init__(self):
        """初始化檢索器：載入 ChromaDB 集合並建立 BM25 索引。"""
        self._anthropic = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )

        # ── 載入 ChromaDB 向量索引 ──────────────────────────────────
        if not Path(CHROMA_DIR).exists():
            raise RuntimeError(
                f"ChromaDB 不存在於 {CHROMA_DIR}，"
                "請先執行 `python ingestion.py` 進行資料攝取。"
            )

        try:
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=EMBEDDING_MODEL
            )
            chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
            self.collection = chroma_client.get_collection(
                COLLECTION_NAME, embedding_function=ef
            )

            # ── 載入全部文件以建立 BM25 記憶體索引 ─────────────────────
            all_docs = self.collection.get(include=["documents", "metadatas"])
            self.documents : list[str]  = all_docs["documents"]
            self.metadatas : list[dict] = all_docs["metadatas"]
            self.ids       : list[str]  = all_docs["ids"]

            if not self.documents:
                print("[警告] 資料庫為空，檢索功能將無法正常運作。")

            # 建立 BM25 索引（字級別分詞）
            tokenized_corpus = [tokenize_chinese(doc) for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_corpus)

            print(
                f"[檢索] 初始化完成：BM25 索引建立完畢，"
                f"共 {len(self.documents)} 個條文"
            )
        except Exception as e:
            print(f"[錯誤] 初始化檢索器失敗：{e}")
            # 確保即使初始化失敗，屬性也存在，避免後續 crash
            self.collection = None
            self.bm25 = None
            self.documents = []

    # ── BM25 關鍵字搜尋 ─────────────────────────────────────────────

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        BM25 Okapi 關鍵字搜尋。
        """
        if not self.bm25:
            return []

        try:
            tokenized_query = tokenize_chinese(query)
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k]

            results = []
            for rank, idx in enumerate(top_indices):
                # 過濾掉分數過低的結果 (選用)
                if scores[idx] <= 0:
                    continue
                    
                results.append({
                    "rank"     : rank,
                    "score"    : float(scores[idx]),
                    "document" : self.documents[idx],
                    "metadata" : self.metadatas[idx],
                    "id"       : self.ids[idx],
                })
            return results
        except Exception as e:
            print(f"[檢索] BM25 搜尋錯誤：{e}")
            return []

    # ── 向量語意搜尋 ─────────────────────────────────────────────────

    def vector_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        ChromaDB cosine 語意向量搜尋。
        加入錯誤處理，若資料庫連線失敗回傳空列表。
        """
        if not self.collection:
            return []

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            if not results["documents"] or not results["documents"][0]:
                return []

            output = []
            for rank, (doc, meta, dist, doc_id) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                results["ids"][0],
            )):
                output.append({
                    "rank"     : rank,
                    "score"    : 1.0 - float(dist),   # cosine distance → similarity
                    "document" : doc,
                    "metadata" : meta,
                    "id"       : doc_id,
                })
            return output
        except Exception as e:
            print(f"[檢索] 向量搜尋失敗（可能為資料庫連線問題）：{e}")
            return []

    # ── RRF 融合 ─────────────────────────────────────────────────────

    def rrf_fusion(
        self,
        bm25_results  : list[dict],
        vector_results: list[dict],
        k             : int = RRF_K,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion（RRF）融合排序。
        保留雙檢索來源的原始分數與排名，以利後續除錯與日誌追蹤。
        """
        rrf_scores: dict[str, float] = {}
        doc_map   : dict[str, dict]  = {}

        # 1. 處理 BM25 結果
        for item in bm25_results:
            doc_id = item["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + item["rank"] + 1)
            if doc_id not in doc_map:
                # 複製一份乾淨的 dict，避免污染原始資料
                doc_map[doc_id] = {"id": doc_id, "document": item["document"], "metadata": item["metadata"]}
            # 記錄 BM25 的軌跡
            doc_map[doc_id]["bm25_rank"] = item["rank"]
            doc_map[doc_id]["bm25_score"] = item["score"]

        # 2. 處理 Vector 結果
        for item in vector_results:
            doc_id = item["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + item["rank"] + 1)
            if doc_id not in doc_map:
                doc_map[doc_id] = {"id": doc_id, "document": item["document"], "metadata": item["metadata"]}
            # 記錄 Vector 的軌跡
            doc_map[doc_id]["vector_rank"] = item["rank"]
            doc_map[doc_id]["vector_score"] = item["score"]

        # 3. 依 RRF 分數降序排序
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        fused = []
        for rank, doc_id in enumerate(sorted_ids):
            item = doc_map[doc_id]
            item["rrf_score"] = rrf_scores[doc_id]
            item["rrf_rank"]  = rank
            fused.append(item)

        return fused

    # ── Claude 重新排序 ──────────────────────────────────────────────

    def rerank_with_claude(
        self,
        query     : str,
        candidates: list[dict],
        top_n     : int = 5,
    ) -> list[dict]:
        """
        使用 Claude 模型對 Top-10 候選條文重新排序。
        加強版 JSON 解析防護，避免 LLM 輸出 Markdown 導致錯誤。
        """
        if not candidates:
            return []

        top_candidates = candidates[:10]

        # 組建候選條文摘要（節省 token，每筆僅取前 400 字）
        candidates_text = "\n\n".join([
            f"[候選 {i + 1}] {item['metadata']['article_id']}\n"
            f"{item['document'][:400]}..."
            for i, item in enumerate(top_candidates)
        ])

        prompt = (
            f"你是保險條款專家。請根據使用者問題，從以下候選條文中"
            f"選出最相關的 {top_n} 條，並以重要性降序排列。\n\n"
            f"使用者問題：{query}\n\n"
            f"候選條文：\n{candidates_text}\n\n"
            f"請以 JSON 格式回傳選中的候選編號（1-based），"
            f"例如：{{\"selected\": [1, 3, 5, 2, 4]}}\n"
            f"只回傳 JSON，不要其他說明。"
        )

        try:
            response = self._anthropic.messages.create(
                model=RERANK_MODEL,
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}],
            )
            raw_text = response.content[0].text.strip()
            
            # 增強防護：用正則表達式萃取 JSON 區塊，無視 Markdown 標記或閒聊
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if not match:
                raise ValueError(f"無法從模型回覆中提取 JSON 格式: {raw_text}")
                
            json_str = match.group(0)
            result = json.loads(json_str)
            
            selected_indices = [
                i - 1 for i in result.get("selected", [])  # 用 get 避免 Key Error
                if 1 <= i <= len(top_candidates)
            ]
            reranked = [top_candidates[i] for i in selected_indices]

            # 補足若 Claude 選的數量不足 top_n
            existing_ids = {r["id"] for r in reranked}
            for c in top_candidates:
                if len(reranked) >= top_n:
                    break
                if c["id"] not in existing_ids:
                    reranked.append(c)

            return reranked[:top_n]

        except Exception as e:
            print(f"[重排] Claude 重排失敗，回退至 RRF 排序：{e}")
            return top_candidates[:top_n]

    # ── 主檢索介面 ───────────────────────────────────────────────────

    def retrieve(
        self,
        query      : str,
        top_k      : int  = 5,
        use_rerank : bool = True,
    ) -> list[dict]:
        """
        完整混合式檢索管線：BM25 + 向量 + RRF + Claude 重排。
        """
        bm25_results   = self.bm25_search(query, top_k=10)
        vector_results = self.vector_search(query, top_k=10)
        
        # 若兩者皆空，直接返回空列表
        if not bm25_results and not vector_results:
            return []

        fused = self.rrf_fusion(bm25_results, vector_results)

        if use_rerank and fused:
            return self.rerank_with_claude(query, fused, top_n=top_k)
        return fused[:top_k]

    def keyword_only(self, query: str, top_k: int = 5) -> list[dict]:
        return self.bm25_search(query, top_k=top_k)