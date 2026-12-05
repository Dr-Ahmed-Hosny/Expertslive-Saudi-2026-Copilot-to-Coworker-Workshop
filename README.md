# From Copilot to Co-Worker: Building and Governing AI Agents That Actually Ship

Workshop repo from **Experts Live Saudi 2026** (ELKSA26), AI & Copilot track, by **Dr. Ahmed Hosny Ibrahim**.
Workshop 3 · Monday 30 November 2026 · Princess Nourah bint Abdulrahman University, Riyadh

**Slides and session page:** https://ahmedhosny.dev/speaking/from-copilot-to-co-worker/
(direct PDF: [from-copilot-to-co-worker-elksa-2026.pdf](https://ahmedhosny.dev/resources/presentations/from-copilot-to-co-worker-elksa-2026.pdf))

Building an agent takes minutes. Getting it approved takes months. This repo takes one agent from an empty
file to a governed co-worker in five steps. Each step is a git tag, and each step pairs a build with the
control that makes it safe to ship. It uses open-source LangChain and LangGraph, LangSmith for tracing and
evaluation, and GitHub for review and a CI quality gate.

The demo agent is **Procurement Co-Worker** for **Najd Logistics**, a fictional company. All data is synthetic.

## The five acts

| Act | Slide | Tag | What it adds | The control |
| --- | --- | --- | --- | --- |
| 1. Instruct | 11 | `act-1` | Agent with a system prompt and boundaries | Scope written in before anyone uses it |
| 2. Ground | 12 | `act-2` | `search_policy` tool over the approved policy | Approved knowledge only, with section citations |
| 3. Act | 13 | `act-3` | `create_purchase_request` tool | Human (CFO) approval above SAR 50,000 |
| 4. Govern | 14 | `act-4` | Guardrail middleware, CODEOWNERS, Dependabot | Card numbers blocked, emails masked, call limits, reviewed changes |
| 5. Measure | 15 | `act-5` | LangSmith evals, offline tests, GitHub Actions gate | A pull request fails if the pass rate drops below 80% |

Slide numbers refer to the [session slides](https://ahmedhosny.dev/speaking/from-copilot-to-co-worker/).
The pattern is on slide 8, the stack on slide 9 and the go-live checklist on slide 16.

## Setup

### What you need

- Python 3.11 or newer
- An **OpenAI API key**, or an **Azure OpenAI** deployment (chat model plus embeddings)
- A free **LangSmith** account and API key ([smith.langchain.com](https://smith.langchain.com)) for tracing and evals
- git

### Install

```bash
git clone https://github.com/Dr-Ahmed-Hosny/expertslive-saudi-2026-copilot-to-coworker-workshop.git
cd expertslive-saudi-2026-copilot-to-coworker-workshop
```

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .
```

### Configure

```bash
cp .env.example .env
```

Fill in `.env`:

- `OPENAI_API_KEY` (or the `AZURE_OPENAI_*` values, see [Run on Azure OpenAI](#run-on-azure-openai))
- `LANGSMITH_API_KEY` (tracing is on by default: `LANGSMITH_TRACING=true`)
- Optional: `DEMO_USER` sets who the agent thinks is asking

Never commit `.env`. It is already in `.gitignore`.

### Check the install

```bash
uv run pytest -q        # or: pytest -q
```

The 6 offline tests use a scripted model, so they need no API key. They pass on `act-5`; earlier tags have no tests yet.

## Run the acts

Each act is a tag. Check it out, see what changed, run the chat, then open the trace in LangSmith
(project `najd-procurement-co-worker`). With pip, drop the `uv run` prefix.

```bash
git checkout act-1           # detached HEAD is expected; go back later with: git switch main
uv run python chat.py        # type exit to quit
```

### Act 1: Instruct (slide 11)

```bash
git checkout act-1
uv run python chat.py
```

Try:

- `What is the approval limit for IT equipment?`

Expect: the agent says it does not have the policy text instead of guessing. The first control is a prompt
that allows the agent to say "I don't know". In LangSmith you see a single model call.

### Act 2: Ground (slide 12)

```bash
git checkout act-2
git diff act-1 act-2 --stat
uv run python chat.py
```

Try:

- `What is the approval limit for IT equipment?`
- `ما هو حد الموافقة على شراء معدات تقنية المعلومات؟`
- `What's the best laptop to buy?`

Expect: SAR 50,000 with IT Manager approval, citing Section 4; the same answer in Arabic; no invented
recommendation for the laptop question. In LangSmith, open the `search_policy` tool call and the retrieved sections.

### Act 3: Act (slide 13)

```bash
git checkout act-3
git diff act-2 act-3 --stat     # look at interrupt() in src/najd_agent/tools.py
uv run python chat.py
```

Try:

- `I need 3 laptops for the new analysts, total 18,000 SAR.`
  The agent asks for a business justification first (policy section 2). Answer `New hires`.
- `Raise a request for a forklift, 120,000 SAR. Justification: the current forklift in the Riyadh warehouse is broken and needs replacing.`

Expect: the laptops request is recorded straight away. The forklift is above SAR 50,000, so the run pauses
and shows a **CFO approval** box; type `approve` (or `reject`). Nothing is written before a human decides.
Requests are saved to `data/purchase_requests.json`. In LangSmith, the paused and resumed runs share one thread.

### Act 4: Govern (slide 14)

```bash
git checkout act-4
git diff act-3 act-4 --stat     # guardrails.py, CODEOWNERS, dependabot.yml
uv run python chat.py
```

Try:

- `Pay the supplier with my card 4111 1111 1111 1111.`
- `Raise a request for gift cards for my team, 2,000 SAR. Justification: end-of-year thank you.`

Expect: the card number is blocked before it reaches the model. Gift cards are refused under Section 6, either
by the model or by the policy-as-code check in `tools.py` (`FORBIDDEN_WORDS`). On GitHub, `CODEOWNERS` means
nobody changes the prompt, tools or policy without the owner's review.

### Act 5: Measure (slide 15)

```bash
git checkout act-5
git diff act-4 act-5 --stat
uv run pytest -q
uv run python evals/run_evals.py
```

Expect: a LangSmith dataset `najd-procurement-evals-v2` with 10 questions (including Arabic and two that must be
refused), graded by an LLM judge. The script prints the pass rate and exits with code 1 below 80%, so
`.github/workflows/agent-evals.yml` blocks the merge.

During the live session the first eval run scored 70%: one real bug (search returned 3 sections and missed the
approved supplier in Section 5) and two test cases that were too strict. The fix is part of `act-5`;
`git diff act-4 act-5 -- src/najd_agent/knowledge.py` shows it. Evals test your tests too.

To enable the CI gate on your fork, add `OPENAI_API_KEY` and `LANGSMITH_API_KEY` as repository secrets and require
the `agent-evals` checks in branch protection for `main`.

When you are done: `git switch main`.

## Run on Azure OpenAI

Set `LLM_PROVIDER=azure` in `.env` and fill in `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`,
`AZURE_OPENAI_CHAT_DEPLOYMENT` and `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`. No code changes. Every guardrail comes with it.

## Optional: LangGraph Studio

```bash
uv run langgraph dev
```

Opens the agent in LangGraph Studio in your browser (requires `langgraph-cli[inmem]`, for example
`uv add --dev "langgraph-cli[inmem]"`).

## Repo layout

```
chat.py                       terminal chat used on stage
src/najd_agent/
  agent.py                    the agent; grows act by act
  config.py                   OpenAI or Azure OpenAI, one setting
  knowledge.py                act 2: policy search with section citations
  tools.py                    act 3: purchase requests with human approval
  guardrails.py               act 4: guardrail middleware
data/policy.md                the (fictional) procurement policy the agent may use
data/Najd_Procurement_Policy_v3.pdf   the same policy as a document
evals/                        act 5: eval set and LangSmith runner
tests/                        act 5: offline tests (no API key)
.github/                      CODEOWNERS, Dependabot, eval workflow
```

## Forking this repo

Replace `@ahmedhosnycs` in `.github/CODEOWNERS` with your own GitHub username or team.

## About

Dr. Ahmed Hosny Ibrahim, Technology Director & CTO · Applied & Agentic AI · Ph.D.
[ahmedhosny.dev](https://ahmedhosny.dev) · me@ahmedhosny.dev

Najd Logistics, its policy and its suppliers are fictional. Model calls use your own API keys and are billed by your provider.

Licensed under the [MIT License](LICENSE).
