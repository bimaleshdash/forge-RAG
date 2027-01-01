"""Send one sample request through the local API without starting a server."""

import asyncio
import json

import httpx

from forge_rag.app import create_app
from forge_rag.config import Settings
from forge_rag.generation import ExtractiveGenerator


async def run_demo() -> None:
    app = create_app(settings=Settings(), generator=ExtractiveGenerator())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://forge-rag.local") as client:
        response = await client.post(
            "/v1/ask",
            json={"question": "What happens when no evidence is found?", "top_k": 1},
        )
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


def main() -> None:
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()