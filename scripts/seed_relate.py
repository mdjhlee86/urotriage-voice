#!/usr/bin/env python3
"""(Re)build the committed Relate store from src/relate_seed.py.

Usage:
    python3 scripts/seed_relate.py [path]   # default: repo-root urotriage.rl

The committed store holds the ontology + synthetic demo sessions only.
Runtime sessions go to the gitignored copy (see relate_store).
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

if __name__ == "__main__":
    from relate_seed import seed
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        REPO_ROOT, "urotriage.rl")
    nodes, rels = seed(target)
    print(f"seeded {target}: {nodes} nodes, {rels} relationships")
