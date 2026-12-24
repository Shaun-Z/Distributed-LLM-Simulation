"""Passes TCP connections on with a delay in each direction: the internet between two homes.

python prototype/homes/relay.py DELAY_MS PORT:TARGET_PORT ...
"""

from __future__ import annotations

import asyncio
import contextlib
import sys


async def one_way(reader, writer, delay_s):
    """Every piece leaves ``delay_s`` after it came, and so does the end of the connection."""
    clock = asyncio.get_running_loop().time
    line = asyncio.Queue(1000)

    async def take():
        with contextlib.suppress(OSError):
            while piece := await reader.read(65536):
                await line.put((clock() + delay_s, piece))
        await line.put((clock() + delay_s, None))

    taking = asyncio.create_task(take())
    try:
        while True:
            due, piece = await line.get()
            await asyncio.sleep(max(0, due - clock()))
            if piece is None:
                return
            writer.write(piece)
            await writer.drain()
    except OSError:
        pass
    finally:
        taking.cancel()


async def serve(port, target, delay_s):
    async def connect(reader, writer):
        far_writer = None
        try:
            far_reader, far_writer = await asyncio.open_connection("127.0.0.1", target)
            tasks = [
                asyncio.create_task(one_way(reader, far_writer, delay_s)),
                asyncio.create_task(one_way(far_reader, writer, delay_s)),
            ]
            # HTTP connections end in both directions at once.
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                task.cancel()
        except OSError:
            pass
        finally:
            for w in (writer, far_writer):
                if w:
                    w.close()

    return await asyncio.start_server(connect, "127.0.0.1", port)


async def main(delay_ms, pairs):
    servers = [await serve(int(p), int(t), delay_ms / 1000) for p, t in pairs]
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]), [p.split(":") for p in sys.argv[2:]]))
