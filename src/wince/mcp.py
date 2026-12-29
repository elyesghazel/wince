"""MCP server on stdio with one tool, for agents that make audio or video."""

import sys
from dataclasses import asdict

from .ear import hear

INSTALL = 'the MCP server needs an extra: pip install "wince[mcp]"  (or: uvx --from "wince[mcp]" wince mcp)'


def listen(path: str) -> dict:
    """Listen to a finished audio or video file and return what sounds wrong and when.

    Faults: buried (voice buried under the music), harsh (voice thin or harsh), offbeat
    (cut lands off the beat). Times are in seconds. An empty list means nothing was heard,
    not that the mix is good. Give an absolute path.
    """
    duration, faults = hear(path)
    return {"file": path, "duration": duration, "faults": [asdict(f) for f in faults]}


def serve():
    try:
        from mcp.server.fastmcp import FastMCP as Server
    except ImportError:
        try:
            from mcp.server.mcpserver import MCPServer as Server  # mcp 2 renamed it
        except ImportError:
            print(f"wince: {INSTALL}", file=sys.stderr)
            return 2
    server = Server("wince")
    server.tool()(listen)
    server.run()
    return 0
