import pytest
from langgraph.pregel import Pregel

from agents.graph import graph
from agents.others.tools import calculator


def test_graph_compiles() -> None:
    assert isinstance(graph, Pregel)


def test_calculator_tool() -> None:
    result = calculator.invoke({"expression": "2 + 3 * 4"})
    assert result == "14"


def test_calculator_allows_small_exponents() -> None:
    assert calculator.invoke({"expression": "2 ** 10"}) == "1024"


def test_calculator_rejects_dangerous_exponent() -> None:
    with pytest.raises(ValueError, match="Exponent"):
        calculator.invoke({"expression": "9 ** 1000"})
