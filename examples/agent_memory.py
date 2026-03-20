"""Agent Memory — demonstrates multi-scope memory, graph traversal, and MQL.

This example simulates an AI agent that works across multiple projects and
uses LociDB to maintain context across conversations.
"""

from locidb import LociDB
from locidb.query import execute

loci = LociDB(path="./agent_memory.loci")

# ── Simulate agent interactions across scopes ──────────────────────────

# Project: Dropzi
loci.memorize(
    content="Dropzi uses a hub-spoke model for last-mile delivery",
    entities=["Dropzi", "hub-spoke", "delivery"],
    scope="project:dropzi",
)
loci.memorize(
    content="Maximum delivery radius is 15km per hub",
    entities=["Dropzi", "delivery", "radius"],
    scope="project:dropzi",
)
loci.memorize(
    content="Pricing model: base fare + per-km charge + surge multiplier",
    entities=["Dropzi", "pricing"],
    scope="project:dropzi",
)

# User preferences
loci.memorize(
    content="Neetish prefers concise responses with code examples",
    entities=["Neetish", "preferences"],
    scope="user:neetish",
)
loci.memorize(
    content="Neetish is the founder of Dropzi and leads architecture decisions",
    entities=["Neetish", "Dropzi", "architecture"],
    scope="user:neetish",
)

# ── Recall with scope filtering ───────────────────────────────────────

print("=== Dropzi delivery memories ===")
results = loci.recall(
    query="delivery optimization",
    scope="project:dropzi",
    top_k=3,
)
for r in results:
    print(f"  [{r['composite_score']:.3f}] {r['node'].content}")
print()

# ── Graph traversal ───────────────────────────────────────────────────

print("=== Graph: starting from 'Dropzi' ===")
chain = loci.traverse(from_entity="Dropzi", depth=3)
for item in chain:
    indent = "  " * (item["depth"] + 1)
    print(f"{indent}[depth={item['depth']}] {item['node'].content}")
print()

# ── MQL queries ───────────────────────────────────────────────────────

print("=== MQL: RECALL with SIMILAR_TO ===")
results = execute(
    loci,
    '''
    RECALL content, importance FROM memory
    WHERE SIMILAR_TO("how does delivery routing work", threshold=0.3)
    AND ENTITY_MATCH(["Dropzi"])
    LIMIT 3;
    '''
)
for r in results:
    print(f"  {r}")
print()

print("=== MQL: MEMORIZE ===")
results = execute(
    loci,
    '''
    MEMORIZE {
        content: "Agent decided to add real-time tracking to Dropzi",
        entities: ["Dropzi", "tracking", "real-time"],
        scope: "project:dropzi"
    } WITH AUTO_SCORE;
    '''
)
print(f"  {results[0]}")
print()

# ── Stats ─────────────────────────────────────────────────────────────

print("=== Final stats ===")
stats = loci.stats()
for k, v in stats.items():
    print(f"  {k}: {v}")

loci.close()
