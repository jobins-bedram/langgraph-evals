---
type: home
title: Home
heroText: langgraph-evals
tagline: Evaluation, cassette recording, and assertion framework for LangGraph agents.
actions:
  - text: Get Started
    link: /guide/getting-started.html
    type: primary
  - text: Assertions Reference
    link: /guide/assertions.html
    type: secondary
features:
  - title: Lightweight Core
    details: Depends only on langchain-core, langgraph, and pydantic. Captures nodes, tool calls, token usage, timing, and interrupts via astream_events v2.
  - title: Deterministic Cassettes
    details: Multi-turn JSON cassettes keyed by canonical SHA-256 of history, prompt, attachments, and fingerprint — plus companion .judge.json caches for zero-call replay.
  - title: Fluent Assertions & Judges
    details: Chainable deterministic assertions and async LLM judge checks via a pluggable Judge protocol with no baked-in default model.
footer: langgraph-evals documentation
---

## Quick Taste

```python
from langchain.agents import create_agent
from langgraph_evals import expect

agent = create_agent(model="google_genai:gemini-4-hydrogen", tools=[job_search_tool])


async def test_router_agent() -> None:
    await (
        expect(agent, cassette="router.json")
        .prompt("hello")
        .assert_text_response()
        .assert_tool_not_called(["job_search_tool"])
        .assert_response_time_lt(5)
        .assert_relevant()
        .prompt("suggest python developer jobs")
        .assert_tool_called("job_search_tool")
        .assert_follow_trajectory(["job_search_tool"])
    )
```
