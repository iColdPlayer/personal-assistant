# Dependencies Removed

As part of modernizing the personal assistant project, **Streamlit** and **Plotly** have been completely removed from `requirements.txt` and `pyproject.toml`. 

- **Streamlit (`app.py`, `.streamlit/config.toml`)**: Dropped in favor of the native `langgraph dev` server and LangSmith chat interface.
- **Plotly**: Removed alongside the Streamlit UI; generated charts and artifacts are stored in `outputs/` as sidecars/JSON data.
