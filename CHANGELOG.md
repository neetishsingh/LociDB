# Changelog

All notable changes to LociDB will be documented in this file.

## [0.2.0] - 2026-03-20

### Added

- **Persona Store** — persistent user identity, preferences, and communication style
  - `set_persona()`, `get_persona()`, `update_persona()`, `clear_persona()`, `get_persona_prompt()`
  - Auto-injected into LLM adapter system prompts
- **Correction Memory** — explicitly supersede wrong or outdated memories
  - `correct()`, `get_corrections()`
  - Soft-deletes old node, creates `corrects` edge, sets `memory_type="correction"`
- **Contradiction Detector** — auto-scan for conflicting memories
  - `check_conflicts()` with cosine similarity + negation/antonym heuristics
  - Returns `ConflictWarning` with nodes, similarity, reason, and suggested resolution
- **Reasoning Audit Trail** — full traceability of which memories informed responses
  - `store_trace()`, `explain()`, `traces()`, `traces_using_node()`
  - Auto-stored by LLM adapters after every `chat()` call
- **Time-Travel Queries** — query memory state at any point in time
  - `snapshot()`, `timeline()`, `diff()`, `recall(as_of=...)`
  - Soft-delete support enables full temporal history
- **Memory Health Score** — diagnostic scoring across 5 dimensions
  - `health()`, `get_onboarding_questions()`
  - Coverage, freshness, diversity, connectivity, persona dimensions
  - Gap detection and actionable suggestions
- `memory_type` field on `MemoryNode` (`"memory"`, `"correction"`, `"preference"`, `"fact"`)
- `deleted_at` field on `MemoryNode` for soft-delete support
- `forget()` now soft-deletes by default; pass `hard=True` for permanent removal
- SQLite schema migration for backward compatibility with v0.1 databases
- 15+ new CLI commands: `persona set/show/clear`, `explain`, `traces`, `health`, `snapshot`, `timeline`
- LLM adapters now inject persona + corrections + store traces automatically
- Context manager support for `LociDB` (`with LociDB(...) as loci:`)
- 66 new tests (134 total, up from 68)

## [0.1.0] - 2026-03-18

### Added

- Core engine: `memorize()`, `recall()`, `traverse()`, `link()`, `compress()`, `forget()`, `stats()`
- Vector search with sentence-transformers (`all-MiniLM-L6-v2`, 384-dim)
- Knowledge graph with typed, weighted edges
- Importance scoring: recency decay × entity relevance × usage frequency
- Memory compression: hierarchical daily/weekly/knowledge summaries
- Context scoping: per-project, per-user memory isolation
- MQL query language (RECALL, MEMORIZE)
- Memory portability: export/import (native JSON, context_prompt markdown, snapshot text)
- OpenAI adapter with auto-memorize
- Anthropic adapter with auto-memorize
- LangChain-compatible memory backend
- CLI with 10 commands (`loci init/memorize/recall/inspect/query/compress/forget/export/import`)
- 68 tests across 4 test files
