from pathlib import Path
from pydantic import Field, field_validator
from langchain_core.tools import tool

from ..utils.artifacts import record_thread_file
from ..utils.schemas import StrictModel, _validate_filename


ALLOWED_CODE_EXTS = {
    ".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx",
    ".py", ".json", ".sql", ".sh", ".yaml", ".yml", ".svelte", ".vue", '.ipynb',
    ".c", ".h", ".cpp", ".cc", ".go", ".rs", ".swift", ".zig",
}

# ALLOWED_CODE_EXTS = {
#     # Web & Frontend
#     ".html", ".htm", ".xhtml", ".css", ".scss", ".sass", ".less", ".styl",
#     ".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx",
#     ".vue", ".svelte", ".astro", ".wasm", ".wat",
#
#     # Python
#     ".py", ".pyi", ".pyx", ".pxd", ".pxi", ".pyw", ".ipynb",
#
#     # C / C++ / Objective-C
#     ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".inl", ".m", ".mm",
#
#     # C# & .NET
#     ".cs", ".csx", ".vb", ".fs", ".fsi", ".fsx", ".razor", ".cshtml",
#
#     # Java & JVM Languages
#     ".java", ".kt", ".kts", ".scala", ".sc", ".groovy", ".gvy", ".gy", ".gsh",
#     ".clj", ".cljs", ".cljc", ".edn",
#
#     # Systems & Modern Compiled Languages
#     ".go", ".rs", ".swift", ".zig", ".nim", ".cr", ".d", ".v", ".odin", ".ada", ".adb", ".ads",
#
#     # Scripting & Dynamic Languages
#     ".rb", ".erb", ".rake", ".gemspec",
#     ".php", ".phtml", ".php3", ".php4", ".php5", ".phps",
#     ".pl", ".pm", ".t", ".pod",
#     ".lua", ".luau",
#     ".r", ".rmd",
#     ".jl",
#     ".dart",
#     ".ex", ".exs", ".eex", ".heex", ".leex",
#     ".erl", ".hrl",
#     ".hs", ".lhs",
#     ".ml", ".mli",
#     ".elm",
#     ".purs",
#     ".tcl",
#     ".awk",
#
#     # Shell & OS Scripting
#     ".sh", ".bash", ".zsh", ".fish", ".ksh", ".csh", ".tcsh",
#     ".ps1", ".psm1", ".psd1", ".bat", ".cmd", ".vbs",
#
#     # Database & Query Languages
#     ".sql", ".psql", ".plsql", ".tsql", ".pgsql", ".sqlite", ".cql", ".hql", ".graphql", ".gql",
#
#     # Data, Config & Markup
#     ".json", ".jsonc", ".json5", ".jsonl",
#     ".yaml", ".yml",
#     ".toml",
#     ".xml", ".xsd", ".xsl", ".xslt", ".svg",
#     ".ini", ".cfg", ".conf", ".env", ".properties",
#     ".md", ".mdx", ".rst", ".tex", ".latex",
#
#     # Infrastructure, DevOps & Build Systems
#     ".tf", ".tfvars", ".hcl",
#     ".dockerfile", ".containerfile",
#     ".cmake", ".make", ".mk", ".ninja",
#     ".gradle", ".bzl", ".bazel",
#     ".nix",
#
#     # Smart Contracts & Hardware Description
#     ".sol", ".vy", ".move", ".cairo",
#     ".vhdl", ".vhd", ".sv", ".svh",
#
#     # Assembly & Legacy
#     ".asm", ".s", ".f", ".for", ".f90", ".f95", ".f03", ".cob", ".cbl", ".pas", ".pp", ".lisp", ".lsp", ".scm", ".rkt"
# }

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

def _safe_out(filename: str, ext: str) -> Path:
    if not filename.lower().endswith(ext):
        filename += ext
    return OUTPUT_DIR / Path(filename).name


class CreateCodeFileInput(StrictModel):
    filename: str = Field(
        min_length=1,
        max_length=128,
        description="Filename with extension (e.g., 'index.html', 'App.jsx', 'script.ts').",
    )
    content: str = Field(
        min_length=1,
        description="Complete, valid source code to write to the file.",
    )

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        base = _validate_filename(value)
        ext = Path(base).suffix.lower()
        if ext not in ALLOWED_CODE_EXTS:
            raise ValueError(f"Unsupported code extension '{ext}'. Allowed: {sorted(ALLOWED_CODE_EXTS)}")
        return base


@tool(args_schema=CreateCodeFileInput, return_direct=True)
def create_code_file(filename: str, content: str) -> str:
    """Save source code or web UI files (.html, .jsx, .tsx, .ts, .js, .py, .css, .svelte, etc.) to outputs/."""
    ext = Path(filename).suffix.lower()
    out = _safe_out(filename, ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    record_thread_file(out)
    return f"✅ Saved code file to `{out.resolve()}`"


CODING_TOOLS = [
    create_code_file,
]