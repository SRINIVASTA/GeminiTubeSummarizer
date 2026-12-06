import time
from typing import List, Dict, Tuple, Any
from google import genai
from google.genai import types
from google.api_core import retry
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder


class YouTubeRAGService:
    def __init__(
        self,
        documents: List[Document],
        gemini_api_key: str,
        model_name: str = "gemini-2.5-flash",
    ):
        self.documents = documents
        self.model_name = model_name
        self.client = genai.Client(api_key=gemini_api_key.strip())

        is_retriable = lambda e: (isinstance(e, genai.errors.APIError) and e.code in {429, 503})
        if not hasattr(genai.models.Models.generate_content, "__wrapped__"):
            genai.models.Models.generate_content = retry.Retry(predicate=is_retriable)(
                genai.models.Models.generate_content
            )

        self.embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        self.bm25 = BM25Retriever.from_documents(documents)
        self.bm25.k = 8
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def _reciprocal_rank_fusion(self, lists: List[List[Document]], k: int = 60) -> List[Document]:
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        for doc_list in lists:
            for rank, doc in enumerate(doc_list, start=1):
                key = doc.page_content
                doc_map[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [doc_map[key] for key in ranked_keys]

    def _is_broad_summary_request(self, text: str) -> bool:
        triggers = (
            "one by one", "step by step", "step-by-step", "summarize",
            "summary", "overview", "key points", "takeaways", "all points",
            "explain everything", "what is this video about"
        )
        lowered = text.lower()
        return any(t in lowered for t in triggers)

    def _get_overview_chunks(self, count: int = 5) -> List[Document]:
        """Evenly samples chunks across the video for broad summary/step-by-step queries."""
        total = len(self.documents)
        if total <= count:
            return self.documents
        step = max(1, total // count)
        return [self.documents[i] for i in range(0, total, step)][:count]

    def rewrite_query(self, question: str, chat_history: List[Dict[str, str]]) -> str:
        # Grab a tiny sample from the opening chunk so even Turn 1 vague queries have topic context
        opening_context = self.documents[0].page_content[:250] if self.documents else ""
        history_str = (
            "\n".join(f"{m['role']}: {m['content']}" for m in chat_history[-4:])
            if chat_history
            else "No prior messages."
        )

        prompt = (
            "Rewrite the user's message into a clear, keyword-rich standalone search query "
            "for retrieving transcript segments from a YouTube video. "
            "If the user asks a vague follow-up (like 'give one by one' or 'explain more'), "
            "resolve it using the chat history or video opening snippet. "
            "Return ONLY the rewritten search query.\n\n"
            f"Video Opening Snippet:\n{opening_context}\n\n"
            f"Chat History:\n{history_str}\n\n"
            f"User Message: {question}"
        )
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (response.text or question).strip()

    def retrieve_and_rerank(self, query: str, top_k: int = 4) -> Tuple[List[Document], float]:
        faiss_docs = self.vectorstore.similarity_search(query, k=8)
        bm25_docs = self.bm25.invoke(query)
        fused_docs = self._reciprocal_rank_fusion([faiss_docs, bm25_docs])[:10]

        if not fused_docs:
            return [], -99.0

        pairs = [[query, d.page_content] for d in fused_docs]
        scores = self.reranker.predict(pairs)
        scored_docs = sorted(zip(fused_docs, scores), key=lambda x: x[1], reverse=True)

        best_score = float(scored_docs[0][1])
        top_docs = [doc for doc, _ in scored_docs[:top_k]]
        return top_docs, best_score

    def ask(self, question: str, chat_history: List[Dict[str, str]]) -> Dict[str, Any]:
        start_time = time.perf_counter()
        standalone_query = self.rewrite_query(question, chat_history)
        top_docs, best_score = self.retrieve_and_rerank(standalone_query)

        # Fallback for broad "one by one" / "summarize" queries where cross-encoder scores dip
        if (not top_docs or best_score < -2.0) and (
            self._is_broad_summary_request(question) or self._is_broad_summary_request(standalone_query)
        ):
            top_docs = self._get_overview_chunks(count=5)
            best_score = 0.0

        if not top_docs or best_score < -2.0:
            return {
                "answer": "I couldn't find that in this video.",
                "sources": [],
                "rewritten_query": standalone_query,
                "latency_sec": round(time.perf_counter() - start_time, 2),
                "prompt_tokens": 0,
                "output_tokens": 0,
            }

        context_blocks = []
        for doc in top_docs:
            ts = doc.metadata["timestamp"]
            url = doc.metadata["url"]
            context_blocks.append(f"Source ([▶ {ts}]({url})):\n{doc.page_content}")

        system_instruction = (
            "You are a strict video Q&A assistant. Answer the question using ONLY the provided transcript excerpts. "
            "If the answer is not explicitly present in the excerpts, reply exactly: \"I couldn't find that in this video.\"\n\n"
            "Formatting Rules:\n"
            "- Present your answer as a clear bulleted list (one key point per bullet).\n"
            "- End EVERY bullet point with its clickable timestamp link copied verbatim from the excerpt header, "
            "formatted strictly as [▶ MM:SS](URL).\n"
            "- Never invent timestamps or URLs."
        )
        prompt = f"Excerpts:\n{chr(10).join(context_blocks)}\n\nQuestion: {standalone_query}"

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
            ),
        )

        answer_text = response.text or "I couldn't find that in this video."

        # Filter footer sources so only timestamps actually cited in the answer appear in "Jump to moment"
        cited_sources = [
            d.metadata for d in top_docs if d.metadata["timestamp"] in answer_text
        ]
        if not cited_sources and "I couldn't find that in this video." not in answer_text:
            cited_sources = [d.metadata for d in top_docs]

        usage = getattr(response, "usage_metadata", None)
        return {
            "answer": answer_text,
            "sources": cited_sources,
            "rewritten_query": standalone_query,
            "latency_sec": round(time.perf_counter() - start_time, 2),
            "prompt_tokens": getattr(usage, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
        }
