"""Subscribe to events or submit one local image."""

import argparse
import asyncio
import json
import mimetypes
import os
from pathlib import Path

import httpx
from websockets.asyncio.client import connect


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    token = os.environ.get("VISION_API_TOKEN")
    base = args.base.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if args.image:
        mime = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
        async with httpx.AsyncClient(timeout=180) as client:
            response = await client.post(base + "/analyze", headers={**headers, "Content-Type": mime},
                                         content=args.image.read_bytes())
            response.raise_for_status()
            print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        return
    scheme, _, remainder = base.partition("://")
    uri = ("wss" if scheme == "https" else "ws") + "://" + remainder + "/ws/events"
    async with connect(uri) as stream:
        if token:
            await stream.send(json.dumps({"token": token}))
        async for event in stream:
            print(event, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
