# Instructions for the coding agent

This is a support ticket agent: it answers from help docs with citations, or escalates to a human.

- `app/agent.py`: tool loop, system prompt, citation guardrail
- `app/retrieval.py`: chunking, BM25, vector and hybrid search
- `app/tools.py`: tool schemas and order lookup
- `evals/`: labelled tickets and the two eval scripts
- `streamlit_app.py`: demo UI. `app/api.py`: REST API

Rules:
- Run `python -m pytest -q` after every change. Never weaken a test to make it pass.
- Never edit `evals/tickets.jsonl` labels, or copy eval tickets into the prompt, to raise a score.
- Tune on the `dev` split only. Run `test` once at the end.
- Never write a metric in the README that did not come from a real eval run.
- Keep security checks in code, not only in the prompt. The customer email must never come from the model.
- Never print, log or commit API keys.
- Keep it simple: no LangChain, no new dependency without asking.
- Explain each change in plain words, because the owner has to defend it in interviews.
