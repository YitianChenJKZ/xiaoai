"""Why does xiaobrain not hear? Run inside its container by `on-server diagnose`.

Measures each step of a look at the conversation history from this machine, and
whether the speaker itself can be asked instead. Changes nothing: it works on a
copy of the Xiaomi login. Prints no token; it does print the last question.
"""

import asyncio
import json
import os
import shutil
import socket
import ssl
import tempfile
import time

HOSTS = ("userprofile.mina.mi.com", "api2.mina.mi.com", "api.io.mi.com")


def short(error: BaseException) -> str:
    return f"{type(error).__name__} {str(error)[:120]}".strip()


async def reach(host: str, port: int = 443, limit: float = 8.0) -> str:
    """Name, connection and TLS to one host, each with its time."""
    loop, told = asyncio.get_running_loop(), []
    began = time.monotonic()
    try:
        found = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM), limit
        )
    except Exception as error:
        return f"name not found: {short(error)}"
    addresses = list(dict.fromkeys(item[4][0] for item in found))
    told.append(f"name {time.monotonic() - began:.2f} s")
    for address in addresses[:4]:
        began = time.monotonic()
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(address, port), limit
            )
            connected = time.monotonic() - began
            writer.close()
            began = time.monotonic()
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    address,
                    port,
                    ssl=ssl.create_default_context(),
                    server_hostname=host,
                ),
                limit,
            )
            writer.close()
            told.append(
                f"{address}: connected {connected:.2f} s, "
                f"with TLS {time.monotonic() - began:.2f} s"
            )
        except Exception as error:
            told.append(f"{address}: FAILED {short(error)}")
    return "; ".join(told)


async def timed(what: str, call) -> None:
    began = time.monotonic()
    try:
        answer = await asyncio.wait_for(call(), 12.0)
    except Exception as error:
        answer = f"FAILED {short(error)}"
    print(f"  {what}: {time.monotonic() - began:.2f} s, {answer}", flush=True)


async def main(session=None) -> None:
    from xiaobrain.config import Settings
    from xiaobrain.speaker.xiaomi import TOKEN_ENV, XiaomiSpeaker

    if session is None:
        print("Reaching Xiaomi:")
        for host in HOSTS:
            print(f"  {host}: {await reach(host)}", flush=True)
    settings = Settings.load()
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, "mi.token")
        shutil.copy(settings.token_path, copy)
        os.environ.pop(TOKEN_ENV, None)
        settings.token_path = copy
        speaker = XiaomiSpeaker(settings, session=session)
        try:
            await speaker.start()
            print(f"Speaker: model {speaker.hardware}")

            async def history() -> str:
                records = await speaker._fetch_records()
                last = records[0].get("query") if records else None
                return f"ok, {len(records)} records, last {last!r}"

            async def from_the_speaker() -> str:
                raw = await speaker.mina._ubus_request(
                    speaker.device_id, "nlp_result_get", "mibrain", {}
                )
                asked = await speaker.mina.get_latest_ask(speaker.device_id)
                heard = [
                    [a.get("question") for a in m["response"]["answer"]] for m in asked
                ]
                return (
                    f"code {raw.get('code')}, {len(json.dumps(raw))} characters, "
                    f"heard {json.dumps(heard, ensure_ascii=False)[:300]}"
                )

            async def status() -> str:
                return f"playing={await speaker.is_playing()}"

            print("Asking:")
            for _ in range(3):
                await timed("history", history)
                await timed("the speaker's own last result", from_the_speaker)
                await timed("playback status", status)
        finally:
            await speaker.close()


if __name__ == "__main__":
    asyncio.run(main())
