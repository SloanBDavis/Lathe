"""MCP stdio transport for the workspace CAD tools."""

import asyncio
import json
from pathlib import Path

from mcp import stdio_server, types
from mcp.server import Server
from pydantic import TypeAdapter

from .tools import CadToolset


def create_mcp_server(
    workspace: Path, default_model: str = "model.py", default_kernel: str = "occt"
) -> Server:
    tools = CadToolset(workspace, default_model, default_kernel)
    methods = (
        tools.build_and_verify,
        tools.inspect_entities,
        tools.measure,
        tools.render_custom_view,
        tools.export_step,
        tools.get_human_selection,
        tools.export_drawing,
        tools.export_format,
        tools.inspect_bom,
        tools.verify_poses,
        tools.query_geometry,
        tools.inspect_step,
    )
    # A callable adapter derives the schema and validates arguments before invocation.
    adapters = {method.__name__: TypeAdapter(method) for method in methods}
    definitions = [
        types.Tool(
            name=method.__name__,
            description=method.__doc__,
            input_schema=adapters[method.__name__].json_schema(),
        )
        for method in methods
    ]

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=definitions)

    async def call_tool(ctx, params):
        try:
            adapter = adapters[params.name]
            # Validate wire types, including JSON arrays for tuple parameters.
            result = await asyncio.to_thread(
                adapter.validate_json, json.dumps(params.arguments or {}), strict=True
            )
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            return types.CallToolResult(
                is_error=True,
                content=[types.TextContent(text=json.dumps({"error": str(exc)}))],
            )
        return types.CallToolResult(
            content=[types.TextContent(text=json.dumps(result))],
            structured_content=result,
        )

    return Server("cad", on_list_tools=list_tools, on_call_tool=call_tool)


def run_mcp_stdio(
    workspace: Path, default_model: str = "model.py", default_kernel: str = "occt"
) -> None:
    server = create_mcp_server(workspace, default_model, default_kernel)

    async def serve():
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    asyncio.run(serve())
