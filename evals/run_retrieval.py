"""Compare search modes. Needs no API key.

python -m evals.run_retrieval
python -m evals.run_retrieval --modes bm25
"""
import argparse
import json
from pathlib import Path

from app.retrieval import Retriever

TICKETS = Path(__file__).parent / "tickets.jsonl"


def load_tickets(split="all"):
    rows = [json.loads(line) for line in TICKETS.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if split == "all" or r["split"] == split]


def evaluate(retriever, mode, tickets):
    ranks, misses = [], []
    for t in tickets:
        ids = [c.id for c in retriever.search(t["text"], k=4, mode=mode)]
        rank = next((i for i, cid in enumerate(ids, 1) if cid in t["docs"]), None)
        ranks.append(rank)
        if rank is None:
            misses.append(t["id"])
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@4": sum(r is not None for r in ranks) / n,
        "mrr@4": sum(1 / r for r in ranks if r) / n,
        "misses": misses,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["bm25", "vector", "hybrid"])
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    args = p.parse_args()

    tickets = [t for t in load_tickets(args.split) if t.get("docs")]
    retriever = Retriever()
    print(f"{len(tickets)} answerable tickets, split={args.split}\n")
    print("| Mode | Hit@1 | Hit@4 | MRR@4 | Missed ticket ids |\n|---|---|---|---|---|")
    for mode in args.modes:
        m = evaluate(retriever, mode, tickets)
        print(f"| {mode} | {m['hit@1']:.0%} | {m['hit@4']:.0%} | {m['mrr@4']:.2f} | {m['misses'] or '-'} |")


if __name__ == "__main__":
    main()
