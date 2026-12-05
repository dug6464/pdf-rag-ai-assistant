"""Gemini RAG engine with grounded citation QA and follow-up query rewriting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from llama_index.core import PromptTemplate, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from llama_index.core.query_engine import CitationQueryEngine
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

from config import (
    AppConfig,
    MAX_HISTORY_TURNS_FOR_CONTEXT,
    get_config,
)

GROUNDED_CITATION_QA_TEMPLATE = PromptTemplate(
    "You are a helpful, accurate PDF research assistant.\n"
    "Answer the user's question using ONLY the numbered sources provided below.\n"
    "Rules:\n"
    "1. Cite every factual claim using the exact source number(s) in square brackets, "
    "for example: 'Multithreading improves responsiveness [1].'\n"
    "2. Use separate brackets when citing multiple sources, e.g. [1][2] or [1], [2].\n"
    "3. Only cite sources that directly support your statement.\n"
    "4. Do NOT use outside knowledge or invent information not present in the sources.\n"
    "5. If the sources do not contain enough information to answer the question, respond clearly: "
    "'I could not find this information in the uploaded PDF documents.' and do not fabricate citations.\n\n"
    "Numbered sources:\n"
    "------\n"
    "{context_str}\n"
    "------\n"
    "Question: {query_str}\n"
    "Answer: "
)

GROUNDED_CITATION_REFINE_TEMPLATE = PromptTemplate(
    "You are a helpful, accurate PDF research assistant.\n"
    "We have an existing partial answer: {existing_answer}\n"
    "Below are additional numbered sources. Refine the answer ONLY if these sources add "
    "relevant facts from the PDFs, citing them as [1], [2], etc. Do NOT invent information.\n"
    "If the new sources do not help, repeat the existing answer unchanged.\n\n"
    "Numbered sources:\n"
    "------\n"
    "{context_msg}\n"
    "------\n"
    "Question: {query_str}\n"
    "Answer: "
)

CONDENSE_QUESTION_PROMPT = (
    "Given the recent conversation and a follow-up question, rewrite the follow-up question "
    "into a clear, self-contained question so it can be searched in PDF documents.\n"
    "Resolve pronouns and references such as 'it', 'this', 'that', 'they', or 'its advantages' "
    "using the conversation history. Do NOT answer the question. Return ONLY the rewritten question.\n\n"
    "Conversation history:\n"
    "{history}\n\n"
    "Follow-up question: {question}\n"
    "Standalone question:"
)


@dataclass
class CitationSource:
    """Structured citation metadata displayed beneath an AI answer."""

    source_number: int
    filename: str
    page: str
    score: Optional[float]
    content: str
    cited_in_answer: bool = False


@dataclass
class RAGResponse:
    """Complete answer payload returned by the RAG engine."""

    answer: str
    standalone_question: str
    sources: List[CitationSource] = field(default_factory=list)


def create_gemini_models(
    api_key: str,
    config: Optional[AppConfig] = None,
) -> Tuple[BaseEmbedding, LLM]:
    """Instantiate Gemini embedding and LLM clients without storing/logging secrets."""
    cfg = config or get_config()
    embed_model = GoogleGenAIEmbedding(
        model_name=cfg.embedding_model,
        api_key=api_key,
    )
    llm = GoogleGenAI(
        model=cfg.llm_model,
        api_key=api_key,
    )
    return embed_model, llm


def extract_cited_numbers(answer_text: str) -> Set[int]:
    """Parse bracketed citation indices such as [1], [2], or [1, 3] from answer text."""
    cited: Set[int] = set()
    for match in re.findall(r"\[([0-9,\s]+)\]", answer_text or ""):
        for part in match.split(","):
            part = part.strip()
            if part.isdigit():
                cited.add(int(part))
    return cited


def _strip_citation_prefix(text: str) -> str:
    """Remove the internal 'Source N:\\n' prefix added by CitationQueryEngine."""
    return re.sub(r"^Source\s+\d+\s*:\s*\n?", "", text or "").strip()


def format_chat_history_for_condense(
    chat_history: Sequence[Dict[str, Any]],
    max_messages: int = MAX_HISTORY_TURNS_FOR_CONTEXT,
) -> str:
    """Format recent user/assistant turns into compact plain text for query rewriting."""
    if not chat_history:
        return ""

    recent = list(chat_history)[-max_messages:]
    lines: List[str] = []
    for msg in recent:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content or role not in {"user", "assistant"}:
            continue
        label = "User" if role == "user" else "Assistant"
        # Trim very long assistant responses to keep prompt concise
        if len(content) > 500:
            content = content[:500].rstrip() + "..."
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def rewrite_followup_question(
    llm: LLM,
    question: str,
    chat_history: Sequence[Dict[str, Any]],
) -> str:
    """Rewrite a follow-up question into a standalone query when history exists."""
    cleaned_question = (question or "").strip()
    if not cleaned_question or not chat_history:
        return cleaned_question

    history_text = format_chat_history_for_condense(chat_history)
    if not history_text:
        return cleaned_question

    prompt = CONDENSE_QUESTION_PROMPT.format(
        history=history_text,
        question=cleaned_question,
    )
    completion = llm.complete(prompt)
    rewritten = str(completion).strip().strip('"').strip("'")
    return rewritten or cleaned_question


def build_citation_query_engine(
    index: VectorStoreIndex,
    llm: LLM,
    similarity_top_k: int = 4,
    citation_chunk_size: int = 512,
    citation_chunk_overlap: int = 50,
) -> CitationQueryEngine:
    """Create a grounded CitationQueryEngine backed by the given VectorStoreIndex."""
    return CitationQueryEngine.from_args(
        index=index,
        llm=llm,
        similarity_top_k=similarity_top_k,
        citation_chunk_size=citation_chunk_size,
        citation_chunk_overlap=citation_chunk_overlap,
        citation_qa_template=GROUNDED_CITATION_QA_TEMPLATE,
        citation_refine_template=GROUNDED_CITATION_REFINE_TEMPLATE,
    )


def extract_sources_from_response(
    response: Any,
    answer_text: str,
) -> List[CitationSource]:
    """Extract ordered, 1-indexed CitationSource items matching [1]..[N] citations."""
    cited_numbers = extract_cited_numbers(answer_text)
    sources: List[CitationSource] = []

    raw_nodes = getattr(response, "source_nodes", None) or []
    for idx, node_with_score in enumerate(raw_nodes, start=1):
        node = getattr(node_with_score, "node", node_with_score)
        metadata = getattr(node, "metadata", {}) or {}

        filename = metadata.get("file_name") or metadata.get("filename")
        if not filename and metadata.get("file_path"):
            filename = Path(str(metadata["file_path"])).name
        filename = str(filename or "Unknown PDF")

        page = (
            metadata.get("page_label")
            or metadata.get("page_number")
            or metadata.get("page")
            or "Not available"
        )

        raw_score = getattr(node_with_score, "score", None)
        score = round(float(raw_score), 4) if isinstance(raw_score, (int, float)) else None

        raw_content = node.get_content() if hasattr(node, "get_content") else str(node)
        clean_content = _strip_citation_prefix(raw_content)

        sources.append(
            CitationSource(
                source_number=idx,
                filename=filename,
                page=str(page),
                score=score,
                content=clean_content,
                cited_in_answer=(idx in cited_numbers),
            )
        )

    return sources


def answer_question(
    index: VectorStoreIndex,
    llm: LLM,
    question: str,
    chat_history: Optional[Sequence[Dict[str, Any]]] = None,
    similarity_top_k: int = 4,
    citation_chunk_size: int = 512,
    citation_chunk_overlap: int = 50,
) -> RAGResponse:
    """Answer a user question across indexed PDFs with conversation awareness and citations."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a non-empty question.")

    standalone_question = rewrite_followup_question(
        llm=llm,
        question=cleaned_question,
        chat_history=chat_history or [],
    )

    query_engine = build_citation_query_engine(
        index=index,
        llm=llm,
        similarity_top_k=similarity_top_k,
        citation_chunk_size=citation_chunk_size,
        citation_chunk_overlap=citation_chunk_overlap,
    )

    response = query_engine.query(standalone_question)
    answer_text = str(response).strip()
    if not answer_text:
        answer_text = "I could not find this information in the uploaded PDF documents."

    sources = extract_sources_from_response(response, answer_text)
    return RAGResponse(
        answer=answer_text,
        standalone_question=standalone_question,
        sources=sources,
    )


def build_suggested_questions(filenames: Iterable[str]) -> List[str]:
    """Generate helpful starter questions based on currently indexed PDFs without extra API calls."""
    names = [str(name) for name in filenames if name]
    if not names:
        return []

    if len(names) == 1:
        stem = Path(names[0]).stem.replace("_", " ").replace("-", " ")
        return [
            f"What are the main topics covered in {names[0]}?",
            f"Summarize the key concepts and definitions in {stem}.",
            "What benefits, advantages, or challenges are mentioned?",
        ]

    return [
        "Summarize the key topics across all uploaded PDFs.",
        f"How do {names[0]} and {names[1]} relate or differ?",
        "What are the most important definitions or examples mentioned?",
        "What advantages, risks, or limitations are discussed in these documents?",
    ]


def build_followup_suggestions() -> List[str]:
    """Provide one-click follow-up prompts to demonstrate conversational context."""
    return [
        "What are its main advantages?",
        "Can you give a concrete example of this?",
        "Explain this in simpler terms.",
    ]
