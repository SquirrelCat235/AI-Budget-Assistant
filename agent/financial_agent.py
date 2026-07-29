import os
import re
import logging
import pandas as pd
from typing import Dict, Any

# ── Debug logger ─────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

# Lazy imports to avoid heavy loading at module import time

def _load_modules():
    from llm.gemini_client import generate_response
    from agent.tools import (
        expense_summary,
        run_forecast,
        dashboard_insights,
        rag_search,
        personalized_recommendations,
    )
    from rag.retriever import get_dataset_index, get_knowledge_index, retrieve_context
    return generate_response, expense_summary, run_forecast, dashboard_insights, rag_search, personalized_recommendations, get_dataset_index, get_knowledge_index, retrieve_context


class FinancialAssistant:
    """Simple financial assistant that routes queries to tools and uses Gemini for response.
    It relies on keyword-based intent detection and the existing RAG retriever.
    """

    def __init__(self):
        (
            self._gen_response,
            self._expense_summary,
            self._run_forecast,
            self._dashboard_insights,
            self._rag_search,
            self._personalized_recs,
            self._get_dataset_index,
            self._get_knowledge_index,
            self._retrieve_context,
        ) = _load_modules()

        logger.debug("[FinancialAssistant] Initialized. File: %s", __file__)

    # ── Intent Detection (explicit priority, no dict loop) ───────────
    def _detect_intent(self, query: str) -> str:
        """Classify user query into one of five intents.

        Priority order (highest first):
        1. recommendation – savings / budget reduction queries
        2. forecast       – future prediction queries
        3. insight        – dashboard / trend queries
        4. summary        – explicit summary requests only
        5. rag            – everything else (knowledge base / hybrid)
        """
        q = query.lower()

        # ── 1. Recommendation (highest priority) ────────────────────
        recommendation_phrases = [
            "reduce spending", "save money", "cut expenses",
            "reduce budget", "lower monthly expenses", "lower expenses",
            "cut spending", "reduce my", "cut my",
        ]
        recommendation_words = [
            "reduce", "save", "cut", "lower",
            "recommend", "advice", "tips",
        ]
        # Check multi-word phrases first
        if any(phrase in q for phrase in recommendation_phrases):
            return "recommendation"
        # Then single words — but exclude false positives
        # "save" alone should trigger recommendation, but we must avoid
        # matching words like "saving" inside other intents' phrases
        if any(word in q for word in recommendation_words):
            return "recommendation"

        # ── 2. Forecast ─────────────────────────────────────────────
        if any(word in q for word in ["forecast", "predict", "prediction", "next month"]):
            return "forecast"

        # ── 3. Insight ──────────────────────────────────────────────
        if any(word in q for word in ["insight", "dashboard", "trend"]):
            return "insight"

        # ── 4. Summary (only explicit summary requests) ─────────────
        # "spending" alone should NOT trigger summary — it's too ambiguous
        if any(word in q for word in ["summarize", "summary", "total spent", "overview"]):
            return "summary"

        # ── 5. RAG (default fallback) ───────────────────────────────
        return "rag"

    def _extract_target_amount(self, query: str) -> float | None:
        """Extract a monetary amount from the query.
        Supports numbers with optional $ or ₹ symbols and commas.
        Returns float amount or None if not found.
        """
        match = re.search(r"[\$₹]?\s*([0-9,]+(?:\.\d+)?)", query)
        if match:
            amt_str = match.group(1).replace(",", "")
            try:
                return float(amt_str)
            except ValueError:
                return None
        return None

    def _savings_recommendations(self, df: pd.DataFrame, target: float) -> str:
        """Generate savings recommendations to reach a target reduction."""
        from agent.tools import savings_recommendations as tool
        return tool(df, target)

    def process(self, query: str, df, model_type: str = "Linear Regression (Trend)") -> Dict[str, Any]:
        """Process a user query and return response, tool used and retrieval source.

        Parameters
        ----------
        query : str – user question
        df : pd.DataFrame – currently selected financial data (already filtered by user)
        model_type : str – currently selected model from the UI (for forecast tool)
        """
        # ── Debug info ──────────────────────────────────────────────
        logger.debug("[process] Query: %r", query)
        logger.debug("[process] DataFrame shape: %s, columns: %s", df.shape, list(df.columns))
        logger.debug("[process] File: %s", __file__)

        intent = self._detect_intent(query)
        logger.debug("[process] Detected intent: %s", intent)

        tool_used = intent
        retrieval_source = "None"
        context = ""

        if intent == "summary":
            logger.debug("[process] Calling expense_summary tool")
            answer = self._expense_summary(df)

        elif intent == "forecast":
            logger.debug("[process] Calling run_forecast tool")
            answer = self._run_forecast(df, model_type)

        elif intent == "insight":
            logger.debug("[process] Calling dashboard_insights tool")
            answer = self._dashboard_insights(df)

        elif intent == "recommendation":
            target = self._extract_target_amount(query)
            logger.debug("[process] Calling recommendation tool (target=%s)", target)
            if target:
                answer = self._savings_recommendations(df, target)
            else:
                answer = self._personalized_recs(df)

        else:  # rag
            logger.debug("[process] Calling RAG retrieval")
            mode = "auto"
            dataset_index = self._get_dataset_index(df)
            knowledge_index, _ = self._get_knowledge_index()
            context, sources = self._retrieve_context(
                query, df, mode=mode,
                dataset_index=dataset_index,
                knowledge_index=knowledge_index,
            )
            retrieval_source = ", ".join(set(sources)) if sources else "None"
            answer = self._gen_response(query, context)

        logger.debug("[process] Selected tool: %s, Source: %s", tool_used, retrieval_source)
        return {"response": answer, "tool": tool_used, "source": retrieval_source}
