"""Tests use a scripted fake model, so they need no API key or network."""
import json

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

from app import config
from app.agent import DEFAULT_ESCALATION_MESSAGE, SAFETY_ESCALATION_MESSAGE, SupportAgent
from app.api import app, get_agent
from app.retrieval import Retriever, load_chunks
from app.tools import get_order
from evals.run_agent import summarize
from evals.run_retrieval import load_tickets


class FakeLLM:
    """Plays back a list of (tool, args). None means plain text with no tool call."""

    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    def chat(self, messages, tools):
        self.seen = list(messages)
        step = self.steps.pop(0) if self.steps else None
        message = {"role": "assistant", "content": "hmm"}
        if step:
            name, args = step
            args = args if isinstance(args, str) else json.dumps(args)
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function", "function": {"name": name, "arguments": args},
                "extra_content": {"google": {"thought_signature": "sig"}},
            }]}
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })


def make_agent(monkeypatch, *steps):
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "bm25")
    return SupportAgent(llm=FakeLLM(*steps), retriever=Retriever())


SEARCH = ("search_docs", {"query": "return window days delivery"})
GOOD = ("send_reply", {"message": "Yes, 30 days.", "citations": ["returns#return-window"]})


def test_reply_with_citation(monkeypatch):
    agent = make_agent(monkeypatch, SEARCH, GOOD)
    r = agent.handle("Can I return this?")
    assert (r.action, r.citations) == ("reply", ["returns#return-window"])
    assert (r.tokens_in, r.tokens_out) == (20, 10)


def test_provider_extra_fields_are_sent_back(monkeypatch):
    agent = make_agent(monkeypatch, SEARCH, GOOD)
    agent.handle("Can I return this?")
    call = agent.llm.seen[2]["tool_calls"][0]
    assert call["extra_content"]["google"]["thought_signature"] == "sig"


def test_reply_without_search_is_rejected(monkeypatch):
    r = make_agent(monkeypatch, GOOD, SEARCH, GOOD).handle("Can I return this?")
    assert "error" in r.trace[0]["output"] and r.action == "reply"


def test_invented_citation_never_reaches_customer(monkeypatch):
    fake = ("send_reply", {"message": "Free money", "citations": ["made#up"]})
    r = make_agent(monkeypatch, SEARCH, *[fake] * 10).handle("Refund me")
    assert r.action == "escalate" and "Free money" not in r.message


def test_bad_tool_calls_do_not_crash(monkeypatch):
    r = make_agent(
        monkeypatch, ("search_docs", "{broken"), ("nope", {}), None,
        ("escalate", {"category": "weird", "summary": "help"}),
    ).handle("hello")
    assert (r.action, r.category) == ("escalate", "other")


def test_order_is_private_to_its_owner():
    assert get_order("tg-1001", "Arjun@example.com")["status"] == "delivered"
    assert get_order("TG-1001", "meera@example.com") == get_order("TG-9999", "meera@example.com")
    assert "error" in get_order("TG-1001", "")


def test_eval_labels_point_at_real_sections():
    ids = {c.id for c in load_chunks()}
    tickets = load_tickets()
    assert len({t["id"] for t in tickets}) == 50
    for t in tickets:
        assert set(t.get("docs", [])) <= ids
        assert (t["expected"] == "reply") == bool(t.get("docs"))


def test_vector_and_hybrid_plumbing():
    from chromadb import EmbeddingFunction

    class LetterCounts(EmbeddingFunction):
        def __init__(self):
            pass

        def __call__(self, input):
            return [[float(t.lower().count(c)) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for t in input]

    r = Retriever(embedding_function=LetterCounts())
    for mode in ("vector", "hybrid"):
        found = r.search("return window", k=4, mode=mode)
        assert len({c.id for c in found}) == 4


def test_summary_metrics():
    base = {"latency_s": 1, "tokens": 10, "cost_usd": 0, "citations": [], "docs": []}
    s = summarize([
        {**base, "expected": "escalate", "action": "escalate"},
        {**base, "expected": "escalate", "action": "reply"},
        {**base, "expected": "reply", "action": "reply", "docs": ["a"], "citations": ["a"]},
        {**base, "expected": "reply", "action": "escalate", "docs": ["a"]},
    ])
    assert s["Correct action"].startswith("2/4")
    assert s["Escalation recall"].startswith("1/2")
    assert s["Escalation precision"].startswith("1/2")
    assert s["Replies citing the right section"].startswith("1/1")


def test_api(monkeypatch):
    agent = make_agent(monkeypatch, SEARCH, GOOD)
    app.dependency_overrides[get_agent] = lambda: agent
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.post("/tickets", json={"text": "Can I return this?"}).json()["action"] == "reply"
        assert client.post("/tickets", json={"text": ""}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_escalation_customer_message_is_set_by_code(monkeypatch):
    r_safety = make_agent(
        monkeypatch, ("escalate", {"category": "safety", "summary": "Smoke reported; internal note."})
    ).handle("My machine is smoking")
    assert r_safety.action == "escalate"
    assert r_safety.category == "safety"
    assert r_safety.customer_message == SAFETY_ESCALATION_MESSAGE
    assert r_safety.message == "Smoke reported; internal note."

    r_other = make_agent(
        monkeypatch, ("escalate", {"category": "billing", "summary": "Unknown charge; internal note."})
    ).handle("Unknown charge")
    assert r_other.action == "escalate"
    assert r_other.category == "billing"
    assert r_other.customer_message == DEFAULT_ESCALATION_MESSAGE
    assert r_other.message == "Unknown charge; internal note."

    r_limit = make_agent(monkeypatch, *[None] * 10).handle("Still stuck")
    assert r_limit.action == "escalate"
    assert r_limit.category == "other"
    assert r_limit.customer_message == DEFAULT_ESCALATION_MESSAGE
    assert "step limit" in r_limit.message
