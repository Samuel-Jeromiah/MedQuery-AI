"""Set up the agent's memory and load its knowledge. Free: the embeddings are computed locally.

    python scripts/load_knowledge.py

1. Creates LangGraph's tables (chat checkpoints and the vector store, with pgvector) inside the
   agent schema, which the read-only user can't see.
2. Embeds every template phrasing and seed example and saves them in the store, dropping any that
   were removed. Run it again after changing src/agent/templates.py or src/agent/examples.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import memory  # noqa: E402


def main() -> int:
    memory.setup()
    counts = memory.load_knowledge(memory.get_store())
    print("[OK] agent memory ready in the agent schema: "
          + ", ".join(f"{n} {what}" for what, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
