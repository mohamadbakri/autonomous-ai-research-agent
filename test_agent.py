import asyncio

from langgraph.types import Command

from agent import ROOT, build


def test_review_both_decisions():
    async def run(decision):
        graph = build(ROOT / "notes")
        config = {"configurable": {"thread_id": "rail"}}
        state = await graph.ainvoke({"question": "rail tickets"}, config)
        assert "travel.md, line 2" in state["__interrupt__"][0].value["draft"]
        result = await graph.ainvoke(Command(resume=decision), config)
        assert result["approved"] is decision
    for decision in [True, False]:
        asyncio.run(run(decision))


def test_no_match():
    graph = build(ROOT / "notes")
    result = asyncio.run(graph.ainvoke({"question": "parking fees"},
                                      {"configurable": {"thread_id": "empty"}}))
    assert not result["passages"] and not result.get("approved")


def test_reject_invented_source(monkeypatch):
    monkeypatch.setattr("agent.choose", lambda *args: (["S99"], {}))
    graph = build(ROOT / "notes", "mock")
    result = asyncio.run(graph.ainvoke({"question": "rail tickets"},
                                      {"configurable": {"thread_id": "bad"}}))
    assert result["brief"] == "" and not result.get("approved")
