"""LociDB Quickstart — 3 lines to a working memory database."""

from locidb import LociDB

# 1. Open (or create) a database
loci = LociDB(path="./quickstart.loci")

# 2. Store some memories
loci.memorize(
    content="Decided to use hub-spoke model for Dropzi routing",
    entities=["Dropzi", "routing", "architecture"],
    scope="project:dropzi",
)

loci.memorize(
    content="User prefers Python over TypeScript for backend services",
    entities=["Python", "TypeScript", "backend"],
    scope="user:preferences",
)

loci.memorize(
    content="Delivery radius should be capped at 15km for optimal efficiency",
    entities=["Dropzi", "delivery", "optimization"],
    scope="project:dropzi",
)

# 3. Recall relevant memories
print("=== Recalling 'delivery optimization' ===\n")
results = loci.recall(
    query="delivery optimization",
    entities=["Dropzi"],
    top_k=5,
)

for r in results:
    print(f"  [{r['composite_score']:.3f}] {r['node'].content}")
    print(f"         entities={r['node'].entity_tags}")
    print()

# 4. Traverse the memory graph
print("=== Traversing from 'Dropzi' ===\n")
chain = loci.traverse(from_entity="Dropzi", depth=2)
for item in chain:
    indent = "  " * item["depth"]
    print(f"{indent}→ {item['node'].content}")

# 5. Check stats
print(f"\n=== Stats ===")
print(loci.stats())

loci.close()
