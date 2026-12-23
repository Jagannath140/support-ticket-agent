"""Run the full agent on the labelled tickets.

python -m evals.run_agent --name baseline --split dev
Re-running the same name skips finished tickets, so a rate limit never costs you progress.
Use a new --name after you change the prompt, model or settings.
"""
import argparse
import json
import statistics
from pathlib import Path

from app import config
from app.agent import SupportAgent
from evals.run_retrieval import load_tickets

RESULTS = Path(__file__).parent / "results"


def summarize(rows):
    def rate(hits, total):
        return f"{hits}/{total} ({hits / total:.0%})" if total else "n/a"

    should_escalate = [r for r in rows if r["expected"] == "escalate"]
    did_escalate = [r for r in rows if r["action"] == "escalate"]
    both = sum(r["action"] == "escalate" for r in should_escalate)
    replies = [r for r in rows if r["expected"] == "reply" and r["action"] == "reply"]
    cited = sum(bool(set(r["citations"]) & set(r["docs"])) for r in replies)
    out = {
        "Correct action": rate(sum(r["action"] == r["expected"] for r in rows), len(rows)),
        "Escalation recall": rate(both, len(should_escalate)),
        "Escalation precision": rate(both, len(did_escalate)),
        "Replies citing the right section": rate(cited, len(replies)),
        "Median latency": f"{statistics.median(r['latency_s'] for r in rows):.1f}s",
        "Average tokens per ticket": f"{statistics.mean(r['tokens'] for r in rows):,.0f}",
    }
    if config.PRICE_IN or config.PRICE_OUT:
        out["Average cost per ticket"] = f"${statistics.mean(r['cost_usd'] for r in rows):.5f}"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.name}-{args.split}.jsonl"
    rows = []
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    done = {r["id"] for r in rows}
    tickets = load_tickets(args.split)[: args.limit]
    agent = SupportAgent()

    for t in tickets:
        if t["id"] in done:
            continue
        try:
            r = agent.handle(t["text"], t.get("email", ""))
        except Exception as e:
            print(f"Stopped at ticket {t['id']}: {e}\nRun the same command again to resume.")
            break
        row = {
            "id": t["id"], "text": t["text"], "expected": t["expected"], "docs": t.get("docs", []),
            "action": r.action, "category": r.category, "citations": r.citations,
            "retrieved": r.retrieved, "message": r.message, "latency_s": r.latency_s,
            "tokens": r.tokens_in + r.tokens_out, "cost_usd": r.cost_usd,
            "model": config.LLM_MODEL, "retrieval": config.RETRIEVAL_MODE,
        }
        rows.append(row)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{'PASS' if r.action == t['expected'] else 'FAIL'}  #{t['id']:<3} {r.action:<9} {t['text'][:60]}")

    if not rows:
        return
    print(f"\n{len(rows)} of {len(load_tickets(args.split))} tickets, model={config.LLM_MODEL}\n")
    print("| Metric | Result |\n|---|---|")
    for k, v in summarize(rows).items():
        print(f"| {k} | {v} |")
    if config.LLM_RPM > 0:
        print("\nLatency includes waiting for the LLM_RPM throttle. Measure it with LLM_RPM=0.")


if __name__ == "__main__":
    main()
