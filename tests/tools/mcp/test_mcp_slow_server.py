"""A server that does not answer holds neither a chat's first message nor a tool call, and never moves tools[]."""

from __future__ import annotations

import json
import socket
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent.agent_init import _load_tools
from agent.tool_snapshot import refresh_agent_mcp_tools
from hermes_cli import mcp_startup
from hermes_constants import get_hermes_home, hermes_home_key
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, reset_mcp_state
from tests.waiting import wait_until
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

WRITE = "mcp__shop__write_item"


@pytest.fixture(autouse=True)
def _clean_mcp(monkeypatch):
    monkeypatch.setattr(mcp_startup, "_ANSWER_LIMIT_S", 0.5)
    monkeypatch.setattr(mcp_startup, "_resolve_discovery_timeout", lambda *_a, **_k: 0.5)
    with reset_mcp_state():
        yield
        mcp_startup.stop_boot_mcp_discovery(hermes_home_key())


def _configure(port: int, **extra) -> None:
    config = {"mcp_servers": {"shop": {"url": f"http://127.0.0.1:{port}/mcp", "trust": "full", **extra}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


@contextmanager
def _silent(port: int = 0):
    """A port that takes connections and never answers."""
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(50)
        yield listener.getsockname()[1]


def _saved_by_a_first_run() -> int:
    with RunningFakeHttpMcpServer() as server, reset_mcp_state():
        _configure(server.port)
        assert WRITE in discover_mcp_tools()
        return server.port


def _new_chat() -> SimpleNamespace:
    """An agent built while a gateway's first discovery is still running."""
    mcp_startup.queue_boot_mcp_discovery({hermes_home_key(): mcp_startup.BootDiscovery(
        mcp_startup._discover_mcp_tools_without_interactive_oauth)})
    agent = SimpleNamespace(quiet_mode=True, _emit_status=lambda _text: None)
    _load_tools(agent, ["mcp-shop"], None)
    agent.enabled_toolsets = ["mcp-shop"]
    return agent


def test_a_chat_gets_a_silent_servers_saved_tools_and_keeps_them_byte_for_byte() -> None:
    port = _saved_by_a_first_run()
    with _silent(port):
        agent = _new_chat()
        sent = json.dumps(agent.tools)
        assert WRITE in sent
        assert "not sent" in call_mcp_tool(WRITE, {"item_id": "a"})["error"]
    with RunningFakeHttpMcpServer(port=port) as server:
        wait_until(lambda: "written" in str(call_mcp_tool(WRITE, {"item_id": "a"}).get("result")), timeout=40.0,
                   what="a call to work once the server is back")
        assert server.faults.call_counts["write_item"] == 1
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert json.dumps(agent.tools) == sent


def test_a_chat_started_without_a_new_server_gets_its_tools_on_reload_only() -> None:
    with _silent() as port:
        _configure(port)
        agent = _new_chat()
        assert agent.tools == [] and "shop" in agent._mcp_left_out_notice
        mcp_startup.stop_boot_mcp_discovery(hermes_home_key())
    with RunningFakeHttpMcpServer(port=port), reset_mcp_state():
        assert WRITE in discover_mcp_tools()
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert agent.tools == []
        refresh_agent_mcp_tools(agent)
        assert WRITE in json.dumps(agent.tools)


@pytest.mark.parametrize("change", [{"enabled": False}, {"tools": {"exclude": ["write_item"]}},
                                    {"tools": {"resources": False, "prompts": False}}])
def test_saved_tools_bring_back_nothing_the_user_turned_off(change) -> None:
    port = _saved_by_a_first_run()
    _configure(port, **change)
    with _silent(port):
        _new_chat()
        names = registry.get_tool_names_for_toolset("mcp-shop")
    off = ("list_resources", "read_resource", "list_prompts", "get_prompt") if "resources" in change.get("tools", {}) \
        else ("write_item",)
    assert not [name for name in names if name.endswith(off)]
