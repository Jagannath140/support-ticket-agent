# Support Ticket Agent

An LLM agent that reads a customer ticket, searches the help docs, and either **replies with citations** or **escalates to a human**. The store, customers and tickets are fictional.

**Live demo:** TODO | **Video:** TODO

```mermaid
flowchart LR
    T[Ticket] --> A[LLM agent]
    A <--> S[search_docs<br/>vector search]
    A <--> O[get_order<br/>owner check]
    A --> G{Citations<br/>valid?}
    G -- no --> A
    G -- yes --> R[Reply]
    A --> H[Escalate to human<br/>code-set customer message]
```

## Results

The 50 labelled tickets are split into `dev` (25 tickets, used for tuning) and `test` (25 tickets, run once after freezing the agent). All agent runs below used `gemini-3.5-flash-lite` (an earlier `gemini-3.6-flash` baseline hit the 20 requests/day free-tier limit after 7/25 `dev` tickets, passing 7/7).

### Retrieval (`evals.run_retrieval`)

**`dev` split (17 answerable tickets)**

| Mode | Hit@1 | Hit@4 | MRR@4 | Missed ticket ids |
|---|---|---|---|---|
| bm25 | 47% | 71% | 0.55 | [1, 5, 13, 41, 43] |
| vector | 65% | 88% | 0.75 | [5, 41] |
| hybrid | 53% | 82% | 0.65 | [1, 5, 41] |

**`test` split (16 answerable tickets)**

| Mode | Hit@1 | Hit@4 | MRR@4 | Missed ticket ids |
|---|---|---|---|---|
| bm25 | 62% | 69% | 0.65 | [6, 10, 12, 18, 20] |
| vector | 69% | 100% | 0.80 | - |
| hybrid | 81% | 94% | 0.86 | [20] |

### Agent (`evals.run_agent`, `gemini-3.5-flash-lite`)

| Run | Split | Tickets | Correct action | Escalation recall | Escalation precision | Replies citing right section | Avg tokens/ticket |
|---|---|---|---|---|---|---|---|
| `lite-hybrid` | `dev` | 25 | 24/25 (96%) | 8/8 (100%) | 8/9 (89%) | 16/16 (100%) | 2,535 |
| `lite-vector` | `dev` | 25 | 24/25 (96%) | 8/8 (100%) | 8/9 (89%) | 16/16 (100%) | 2,341 |
| `final` (`vector` + prompt rule + code-set message) | `dev` | 25 | 24/25 (96%) | 8/8 (100%) | 8/9 (89%) | 16/16 (100%) | 2,524 |
| `final` (`vector` + prompt rule + code-set message) | `test` | 25 | 25/25 (100%) | 9/9 (100%) | 9/9 (100%) | 16/16 (100%) | 2,115 |

- **No accuracy gain claimed on `dev`:** `lite-hybrid`, `lite-vector`, and `final` all scored **24/25 (96%)** on `dev`.
- **Latency:** **4.6s median** (measured only from a 5-ticket unthrottled run: `LLM_RPM=0`, `split=dev`, `--limit 5`, `avg 2,208 tokens/ticket`). The full 25-ticket runs were throttled by `LLM_RPM` and are excluded from latency reporting.

### Failed tickets

- **`dev` — `lite-hybrid`:** `#25` (*"I can't log in and the reset mail never came."*) — expected `reply` citing `account#reset-your-password`, but the model escalated (`account`) even though that section was retrieved at rank #1.
- **`dev` — `lite-vector` and `final`:** `#15` (*"UPI took my money but there is no order in my account. This was this morning."*) — expected `reply` citing `payments#failed-payments`, but the model escalated (`billing`) even though that section was retrieved at rank #1.
- **`test` — `final`:** none (25/25 passed).

## Design decisions

- **Vector search (chosen over hybrid on `dev`).** BM25 and hybrid are still implemented for comparison, and `vector` was chosen as the default because on `dev` it beat `hybrid` on Hit@1 (65% vs 53%), Hit@4 (88% vs 82%), and MRR@4 (0.75 vs 0.65), and matched `lite-hybrid` at 24/25 with fewer average tokens (2,341 vs 2,535). On the held-out `test` split, `vector` reached 100% Hit@4 (0 misses), while `hybrid` had higher Hit@1 (81% vs 69%) and MRR@4 (0.86 vs 0.80).
- **One chunk per section.** Every citation points at a section a person can check.
- **Guardrails in code.** A reply is rejected unless it cites sections retrieved in that run. If the agent runs out of steps, it escalates.
- **Code-set escalation messages.** On every escalation (including hitting the step limit), code sets `Result.customer_message` instead of the model, while keeping the model's summary as an internal support note:
  - `safety` category: *"Please stop using the product and keep away from it. If you can do so safely, turn off the power at the mains. Don't touch the machine or its plug if it is smoking, sparking, wet or has given you a shock. If there is a fire or anyone is hurt, call 112 now. We've passed this to our support team."*
  - All other categories: *"Thanks for telling us. We've passed this to our support team."*
- **Order privacy.** The order lookup uses the session's email, which the model can't set, so prompt injection can't expose another customer's order.
- **No agent framework.** The loop is small and easy to test and debug.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# add your LLM_API_KEY to .env

python -m pytest -q              # no key needed
python -m app.check              # tests key, model and search
streamlit run streamlit_app.py   # demo UI
uvicorn app.api:app --reload     # REST API
```

## Evaluate it

```bash
python -m evals.run_retrieval
python -m evals.run_agent --name baseline --split dev
```

## Limitations

- The docs and tickets are synthetic and few, so scores won't transfer directly to real traffic.
- A valid citation shows the section was retrieved, not that every sentence in the reply is supported by it.
- The demo simulates login with a text box.
