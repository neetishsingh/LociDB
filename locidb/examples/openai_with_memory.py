"""OpenAI + LociDB — chat completion with persistent memory.

Requires:
    pip install locidb[openai]
    export OPENAI_API_KEY=sk-...
"""

from openai import OpenAI
from locidb.adapters import LociMemory

client = OpenAI()
memory = LociMemory(db_path="./openai_memory.loci")

# First conversation — the memory is empty
response = memory.chat(
    client=client,
    model="gpt-4o",
    user_message="I'm building a delivery app called Dropzi. We're considering a hub-spoke routing model.",
    scope="project:dropzi",
)
print("Assistant:", response.choices[0].message.content)
print()

# Second conversation — LociDB injects the previous context automatically
response = memory.chat(
    client=client,
    model="gpt-4o",
    user_message="How should I optimize Dropzi deliveries?",
    scope="project:dropzi",
)
print("Assistant:", response.choices[0].message.content)
print()

# Check what's in memory
print("=== Memory stats ===")
print(memory.db.stats())

memory.close()
