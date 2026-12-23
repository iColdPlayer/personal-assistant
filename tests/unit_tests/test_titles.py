from agents.utils.titles import title_from_prompt


def test_title_from_chart_prompt_uses_readable_prefix() -> None:
    assert (
        title_from_prompt(
            "Create a bar chart of revenue: Jan 12, Feb 18, Mar 15, Apr 22"
        )
        == "Bar chart of revenue"
    )


def test_title_from_prompt_strips_command_but_keeps_meaning() -> None:
    assert title_from_prompt("Check my latest emails") == "Latest emails"
    assert title_from_prompt("Find remote Python jobs open to Indonesia") == (
        "Remote Python jobs open to Indonesia"
    )


def test_title_from_prompt_handles_empty_and_long_text() -> None:
    assert title_from_prompt("   ") == "New chat"
    assert title_from_prompt("Hello") == "Hello"
    long_title = title_from_prompt("a" * 80)
    assert long_title.endswith("…")
    assert len(long_title) <= 37
