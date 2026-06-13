import asyncio
import os


class MCPToolLoader:
    def __init__(self) -> None:
        self._server_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "mcp", "server.py",
        )
        self._tools: list | None = None

    async def get_tools(self) -> list:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        async with MultiServerMCPClient({
            "research-memory": {
                "command": "python",
                "args": [self._server_path],
                "transport": "stdio",
            }
        }) as client:
            return client.get_tools()

    def get_tools_sync(self) -> list:
        if self._tools is None:
            self._tools = asyncio.run(self.get_tools())
        return self._tools
