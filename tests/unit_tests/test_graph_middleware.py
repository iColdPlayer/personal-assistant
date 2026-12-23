import asyncio

from langchain_core.messages import AIMessage, HumanMessage

import agents.graph as graph_module


class _DummyRequest:
    def __init__(self, text: str):
        self.tools = graph_module.ALL_TOOLS
        self.messages = [HumanMessage(content=text)]

    def override(self, **kwargs):
        clone = _DummyRequest("x")
        clone.tools = kwargs.get("tools", self.tools)
        return clone


def test_dynamic_tool_filter_selects_relevant_tools() -> None:
    middleware = graph_module.DynamicToolFilter()

    email_tools = middleware.wrap_model_call(
        _DummyRequest("check my inbox please"),
        lambda req: {t.name for t in req.tools},
    )
    assert email_tools == {
        "check_inbox",
        "search_emails",
        "read_email",
        "sync_inbox",
        "send_email",
        "reply_to_email",
        "list_files",
        "read_document",
    }

    job_tools = middleware.wrap_model_call(
        _DummyRequest("find remote python jobs"),
        lambda req: {t.name for t in req.tools},
    )
    assert job_tools == {
        "search_jobs",
        "read_job_post",
        "list_files",
        "read_document",
    }

    office_tools = middleware.wrap_model_call(
        _DummyRequest("make me a pdf cv"),
        lambda req: {t.name for t in req.tools},
    )
    assert "create_pdf" in office_tools
    assert "read_document" in office_tools
    assert "list_files" in office_tools
    assert "search_emails" not in office_tools

    general_tools = middleware.wrap_model_call(
        _DummyRequest("hello there"),
        lambda req: {t.name for t in req.tools},
    )
    assert general_tools == {
        "calculator",
        "web_search",
        "list_files",
        "read_document",
    }


def test_dynamic_tool_filter_keeps_email_context_for_confirmation() -> None:
    middleware = graph_module.DynamicToolFilter()
    request = _DummyRequest("yes, send it")
    request.messages = [
        HumanMessage(content="write an email to budi@example.com"),
        AIMessage(content="**To:** budi@example.com\n**Subject:** Hi\n**Body:** Hello"),
        HumanMessage(content="yes, send it"),
    ]

    names = middleware.wrap_model_call(request, lambda req: {t.name for t in req.tools})
    assert "send_email" in names


async def _async_collect(request):
    return {t.name for t in request.tools}


def test_dynamic_tool_filter_async_path() -> None:
    middleware = graph_module.DynamicToolFilter()
    names = asyncio.run(
        middleware.awrap_model_call(_DummyRequest("check email"), _async_collect)
    )
    assert "check_inbox" in names
    assert "create_pdf" not in names
