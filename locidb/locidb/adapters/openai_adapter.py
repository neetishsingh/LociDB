"""OpenAI adapter — wraps chat completions with automatic LociDB memory."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..core.db import LociDB


_MEMORY_SYSTEM_TEMPLATE = """You have access to the following relevant memories from previous conversations:

{memories}

Use these memories to provide more contextual and informed responses. If a memory contradicts the current conversation, prefer the current conversation."""


def _format_memories(results: List[Dict]) -> str:
    """Format recall results into a readable string for the system prompt."""
    if not results:
        return "No relevant memories found."
    lines = []
    for i, r in enumerate(results, 1):
        node = r["node"]
        score = r.get("composite_score", r.get("similarity", 0))
        lines.append(f"{i}. [{score:.2f}] {node.content}")
    return "\n".join(lines)


def _extract_entities(text: str) -> List[str]:
    """Simple entity extraction — capitalized multi-word phrases and quoted terms."""
    entities: set[str] = set()
    # Quoted terms
    for m in re.finditer(r'"([^"]+)"', text):
        entities.add(m.group(1))
    # Capitalized words (simplistic NER)
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
        word = m.group(1)
        if len(word) > 2 and word not in {"The", "This", "That", "What", "How", "Why", "When", "Where"}:
            entities.add(word)
    return list(entities)


class LociMemory:
    """Drop-in memory layer for the OpenAI Python client.

    Usage::

        from openai import OpenAI
        from locidb.adapters import LociMemory

        client = OpenAI()
        memory = LociMemory(db_path="./memory.loci")

        response = memory.chat(
            client=client,
            model="gpt-4o",
            user_message="How should I optimize Dropzi deliveries?",
            scope="project:dropzi",
        )
    """

    def __init__(
        self,
        db_path: str = "./memory.loci",
        recall_top_k: int = 8,
        min_importance: float = 0.3,
        time_window_days: Optional[int] = 30,
        auto_memorize: bool = True,
    ) -> None:
        self.db = LociDB(path=db_path)
        self.recall_top_k = recall_top_k
        self.min_importance = min_importance
        self.time_window_days = time_window_days
        self.auto_memorize = auto_memorize

    def chat(
        self,
        client: Any,
        model: str = "gpt-4o",
        user_message: str = "",
        scope: str = "global",
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        entities: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Any:
        """Send a chat completion with automatic memory injection and storage.

        Parameters
        ----------
        client
            An ``openai.OpenAI`` instance.
        model
            Model name.
        user_message
            The new user message.
        scope
            Memory scope filter.
        system_prompt
            Optional base system prompt (memories are appended to it).
        messages
            Optional full message list.  If provided, *user_message* is
            appended as the last user message.
        entities
            Explicit entities for recall.  Auto-extracted if *None*.
        **kwargs
            Forwarded to ``client.chat.completions.create``.
        """
        # 1. Extract entities from the user message
        if entities is None:
            entities = _extract_entities(user_message)

        # 2. Recall relevant memories
        results = self.db.recall(
            query=user_message,
            entities=entities or None,
            scope=scope,
            time_window_days=self.time_window_days,
            min_importance=self.min_importance,
            top_k=self.recall_top_k,
        )

        # 3. Build system prompt with persona + corrections + memories
        persona_text = self.db.get_persona_prompt()
        corrections = self.db.get_corrections(scope=scope, limit=5)
        correction_text = ""
        if corrections:
            correction_lines = ["## Corrections (always apply these):"]
            for c in corrections:
                correction_lines.append(f"- {c.content}")
            correction_text = "\n".join(correction_lines)

        memory_text = _format_memories(results)
        memory_system = _MEMORY_SYSTEM_TEMPLATE.format(memories=memory_text)
        base_system = system_prompt or "You are a helpful assistant."

        parts = [base_system]
        if persona_text:
            parts.append(persona_text)
        if correction_text:
            parts.append(correction_text)
        parts.append(memory_system)
        full_system = "\n\n".join(parts)

        # 4. Build messages
        if messages is None:
            messages = []
        final_messages = [{"role": "system", "content": full_system}]
        final_messages.extend(messages)
        if user_message:
            final_messages.append({"role": "user", "content": user_message})

        # 5. Call OpenAI
        response = client.chat.completions.create(
            model=model,
            messages=final_messages,
            **kwargs,
        )

        # 6. Auto-memorize the exchange
        if self.auto_memorize:
            assistant_content = response.choices[0].message.content or ""
            # Store reasoning trace
            node_ids = [r["node"].id for r in results]
            self.db.store_trace(
                query=user_message,
                node_ids_used=node_ids,
                response=assistant_content[:500],
                scope=scope,
            )
            # Memorize user message
            self.db.memorize(
                content=user_message,
                entities=entities,
                scope=scope,
            )
            # Memorize assistant response
            response_entities = _extract_entities(assistant_content)
            self.db.memorize(
                content=assistant_content,
                entities=response_entities,
                scope=scope,
            )

        return response

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "LociMemory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
