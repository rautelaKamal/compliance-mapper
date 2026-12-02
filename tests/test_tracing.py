"""LangSmith tracing for the live service: off by default, .env only, reaches nested calls.

No network: every socket connection or DNS lookup fails the test (no_network), the
LangSmith Client is replaced by a recording fake, and the shell's tracing variables are
cleared so LangChain cannot add a tracer of its own. Nothing is sent to LangSmith.
"""

import ast
import os
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypedDict
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import LLMResult
from langchain_core.tracers import LangChainTracer
from langsmith import utils as langsmith_utils

from compliance_mapper import config, env_file, llm_client, tracing

QUERY = "All admin logins need an OTP"
# Shell variables that would make LangChain add its own tracer, or make langsmith send
# copies of each run to other endpoints (LANGSMITH_RUNS_ENDPOINTS, langsmith 0.16.3).
SHELL_TRACING_VARS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_RUNS_ENDPOINTS",
    "LANGCHAIN_RUNS_ENDPOINTS",
)


def refuse_network(*args: Any, **kwargs: Any) -> Any:
    """Stand-in for socket functions: any attempt to reach the network fails loudly."""
    raise AssertionError("network access attempted in a tracing test")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block socket connections and DNS lookups for every test in this file."""
    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setattr(socket, "create_connection", refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_network)


def clear_langsmith_env_cache() -> None:
    """Forget what langsmith has read from the environment so far.

    langsmith 0.16.3 caches utils.get_env_var with functools.lru_cache, so an unset
    variable would otherwise still count. The function is overloaded, which hides
    cache_clear from mypy; hence the Any.
    """
    cached: Any = langsmith_utils.get_env_var
    cached.cache_clear()


@pytest.fixture(autouse=True)
def no_shell_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Unset the shell's tracing variables, so only the callbacks a test passes are used.

    The langsmith env cache is cleared before the test and again after it.
    """
    for name in SHELL_TRACING_VARS:
        monkeypatch.delenv(name, raising=False)
    clear_langsmith_env_cache()
    yield
    clear_langsmith_env_cache()


class FakeClient:
    """Records what a langsmith.Client would be built with and sent; never sends anything."""

    def __init__(self, **kwargs: Any) -> None:
        """Keep the constructor arguments (api_url, api_key, tracing_mode)."""
        self.init_kwargs = kwargs
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []

    def create_run(self, **kwargs: Any) -> None:
        """Called by langsmith's RunTree.post when a run starts: record it."""
        self.created.append(kwargs)

    def update_run(self, **kwargs: Any) -> None:
        """Called by langsmith's RunTree.patch when a run ends: record it."""
        self.updated.append(kwargs)


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make tracing.make_tracer build a FakeClient instead of a real langsmith.Client."""
    monkeypatch.setattr(tracing, "Client", FakeClient)


def write_env(tmp_path: Path, text: str) -> Path:
    """Write a throwaway .env file for one test and return its path."""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def the_fake_client(callbacks: list[BaseCallbackHandler]) -> FakeClient:
    """The FakeClient behind the single tracer in callbacks (fails if that is not so)."""
    assert len(callbacks) == 1
    tracer = callbacks[0]
    assert isinstance(tracer, LangChainTracer)
    client = tracer.client
    assert isinstance(client, FakeClient)
    return client


# --- off by default ---------------------------------------------------------------------


def test_off_without_an_env_file(tmp_path: Path, fake_client: None) -> None:
    assert tracing.live_callbacks(tmp_path / "missing.env") == []


@pytest.mark.parametrize(
    "text",
    [
        "LANGSMITH_API_KEY=lsv2-file-key\n",  # key but no opt-in
        "LIVE_TRACING=off\nLANGSMITH_API_KEY=lsv2-file-key\n",
        "LIVE_TRACING=\nLANGSMITH_API_KEY=lsv2-file-key\n",
        "LIVE_TRACING=on\n",  # opt-in but no key
        "LIVE_TRACING=on\nLANGSMITH_API_KEY=\n",  # opt-in but an empty key
    ],
)
def test_off_unless_opted_in_with_a_key(tmp_path: Path, fake_client: None, text: str) -> None:
    assert tracing.live_callbacks(write_env(tmp_path, text)) == []


def test_an_unknown_opt_in_value_fails_loudly(tmp_path: Path, fake_client: None) -> None:
    env = write_env(tmp_path, "LIVE_TRACING=yes\nLANGSMITH_API_KEY=lsv2-file-key\n")
    with pytest.raises(ValueError, match="LIVE_TRACING in .env must be 'on' or 'off'"):
        tracing.live_callbacks(env)


def test_copying_env_example_leaves_tracing_off() -> None:
    example = env_file.parse_env_text((config.REPO_ROOT / ".env.example").read_text("utf-8"))
    for name in (
        tracing.OPT_IN_NAME,
        tracing.API_KEY_NAME,
        tracing.PROJECT_NAME,
        tracing.ENDPOINT_NAME,
    ):
        assert example[name] == ""  # listed, with no value
    assert tracing.tracing_settings(example) is None


# --- on -----------------------------------------------------------------------------------


def test_on_gives_one_tracer_with_the_default_project(tmp_path: Path, fake_client: None) -> None:
    env = write_env(tmp_path, "LIVE_TRACING=on\nLANGSMITH_API_KEY=lsv2-file-key\n")
    callbacks = tracing.live_callbacks(env)
    client = the_fake_client(callbacks)
    assert isinstance(callbacks[0], LangChainTracer)
    assert callbacks[0].project_name == "compliance-mapper-live"
    assert client.init_kwargs == {
        "api_url": "https://api.smith.langchain.com",
        "api_key": "lsv2-file-key",
        "tracing_mode": "langsmith",
    }


def test_on_uses_the_project_and_endpoint_from_the_file(tmp_path: Path, fake_client: None) -> None:
    env = write_env(
        tmp_path,
        "LIVE_TRACING=on\nLANGSMITH_API_KEY=lsv2-file-key\nLANGSMITH_PROJECT=my-live\n"
        "LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com\n",
    )
    callbacks = tracing.live_callbacks(env)
    client = the_fake_client(callbacks)
    assert isinstance(callbacks[0], LangChainTracer)
    assert callbacks[0].project_name == "my-live"
    assert client.init_kwargs["api_url"] == "https://eu.api.smith.langchain.com"


def test_shell_values_are_ignored(
    tmp_path: Path, fake_client: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRACING", "on")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-shell-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "shell-project")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://shell.example.com")
    # Opted in and keyed only in the shell: off.
    assert tracing.live_callbacks(tmp_path / "missing.env") == []
    assert tracing.live_callbacks(write_env(tmp_path, "LIVE_TRACING=on\n")) == []
    # On through the file: the file's key, the default project and endpoint, never the shell's.
    callbacks = tracing.live_callbacks(
        write_env(tmp_path, "LIVE_TRACING=on\nLANGSMITH_API_KEY=lsv2-file-key\n")
    )
    client = the_fake_client(callbacks)
    assert isinstance(callbacks[0], LangChainTracer)
    assert callbacks[0].project_name == "compliance-mapper-live"
    assert client.init_kwargs["api_key"] == "lsv2-file-key"
    assert client.init_kwargs["api_url"] == "https://api.smith.langchain.com"


def test_os_environ_is_unchanged(tmp_path: Path, fake_client: None) -> None:
    before = dict(os.environ)
    tracing.live_callbacks(write_env(tmp_path, "LIVE_TRACING=off\n"))
    tracing.live_callbacks(write_env(tmp_path, "LIVE_TRACING=on\nLANGSMITH_API_KEY=lsv2-k\n"))
    assert dict(os.environ) == before


def test_the_tracing_module_does_not_import_os() -> None:
    source = config.REPO_ROOT / "compliance_mapper" / "tracing.py"
    assert "os" not in imported_modules(source)  # so it cannot read or set os.environ


# --- the callbacks reach the LLM call nested inside a graph node -----------------------


class RecordingHandler(BaseCallbackHandler):
    """Records which runs started and ended, with their parent, to check the nesting."""

    def __init__(self) -> None:
        """Start with no events."""
        self.events: list[dict[str, Any]] = []

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """A graph, a node or a chain started."""
        self.events.append({"event": "chain_start", "run_id": run_id, "parent": parent_run_id})

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """A chat model was called; keep the prompt text."""
        prompt = " ".join(str(m.content) for batch in messages for m in batch)
        self.events.append(
            {
                "event": "chat_model_start",
                "run_id": run_id,
                "parent": parent_run_id,
                "prompt": prompt,
            }
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """A chat model answered."""
        self.events.append({"event": "llm_end", "run_id": run_id, "parent": parent_run_id})


def make_fake_llm_call(reply: str) -> Callable[[str], str]:
    """Shaped like llm_client.make_llm_call: a closure whose .invoke(prompt) gets NO config.

    So the only way callbacks can reach the chat model is LangChain's own propagation of
    the config of the graph run around it.
    """
    chain = FakeListChatModel(responses=[reply]) | StrOutputParser()

    def call(prompt: str) -> str:
        """Ask the fake model; like llm_client's call(), no config is passed."""
        return chain.invoke(prompt)

    return call


class GraphState(TypedDict, total=False):
    """The state of the tiny test graph: the rule in, the answer out."""

    query: str
    answer: str


def run_tiny_graph(
    call: Callable[[str], str], query: str, callbacks: list[BaseCallbackHandler]
) -> dict[str, Any]:
    """Build a one-node LangGraph graph whose node calls the LLM, and invoke it once.

    callbacks go into the invoke config, exactly as the live workflow passes them.
    """
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, StateGraph

    def verify(state: GraphState) -> GraphState:
        """The node: ask the LLM about the query, as the live verify step does."""
        return {"answer": call(f"Does topic X match this rule? {state['query']}")}

    graph = StateGraph(GraphState)
    graph.add_node("verify", verify)
    graph.add_edge(START, "verify")
    graph.add_edge("verify", END)
    result = graph.compile().invoke({"query": query}, config={"callbacks": callbacks})
    return dict(result)


def ancestors(run_id: UUID, parents: dict[UUID, UUID | None]) -> list[UUID]:
    """The chain of parent run ids from run_id up to the root run (root last)."""
    chain: list[UUID] = []
    parent = parents[run_id]
    while parent is not None:
        chain.append(parent)
        parent = parents[parent]
    return chain


def test_callbacks_reach_the_chat_model_inside_a_graph_node() -> None:
    recorder = RecordingHandler()
    result = run_tiny_graph(make_fake_llm_call("match"), QUERY, [recorder])
    assert result["answer"] == "match"
    starts = [e for e in recorder.events if e["event"] == "chat_model_start"]
    assert len(starts) == 1
    assert QUERY in starts[0]["prompt"]
    ends = [e for e in recorder.events if e["event"] == "llm_end"]
    assert [e["run_id"] for e in ends] == [starts[0]["run_id"]]
    # The model run hangs under the node run, which hangs under the graph run: one tree.
    parents = {e["run_id"]: e["parent"] for e in recorder.events if e["event"] != "llm_end"}
    above = ancestors(starts[0]["run_id"], parents)
    assert len(above) >= 2
    assert parents[above[-1]] is None


def test_the_live_tracer_gets_every_run_of_one_graph_invoke(
    tmp_path: Path, fake_client: None
) -> None:
    env = write_env(tmp_path, "LIVE_TRACING=on\nLANGSMITH_API_KEY=lsv2-k\nLANGSMITH_PROJECT=p\n")
    callbacks = tracing.live_callbacks(env)
    run_tiny_graph(make_fake_llm_call("match"), QUERY, callbacks)
    client = the_fake_client(callbacks)
    by_type = {run["run_type"] for run in client.created}
    assert {"chain", "llm"} <= by_type  # the graph and node runs, and the model run
    assert {run["session_name"] for run in client.created} == {"p"}
    assert len({run["trace_id"] for run in client.created}) == 1  # one invoke, one trace
    llm_runs = [run for run in client.created if run["run_type"] == "llm"]
    assert len(llm_runs) == 1
    assert QUERY in str(llm_runs[0]["inputs"])  # the rule text is what would be sent
    assert len(client.updated) == len(client.created)  # every run was also closed


# --- the scored-run guard is untouched --------------------------------------------------


def imported_modules(path: Path) -> set[str]:
    """Every module a Python file imports, also inside functions, as dotted names.

    `from a import b` counts as "a" and "a.b", so `from compliance_mapper import tracing`
    is seen as compliance_mapper.tracing.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_the_guard_still_blocks_the_langsmith_variables() -> None:
    for name in (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_GATEWAY",
    ):
        assert name in llm_client.BLOCKED_ENV_VARS
        assert llm_client.blocked_env_vars_set({name: "true"}) == [name]


@pytest.mark.parametrize(
    "relative", ["scripts/verify_candidates.py", "compliance_mapper/llm_client.py"]
)
def test_scored_run_code_never_imports_tracing(relative: str) -> None:
    path = config.REPO_ROOT / relative
    modules = imported_modules(path)
    assert "compliance_mapper.tracing" not in modules
    assert not any(m == "langsmith" or m.startswith("langsmith.") for m in modules)
    assert "compliance_mapper.tracing" not in path.read_text(encoding="utf-8")
