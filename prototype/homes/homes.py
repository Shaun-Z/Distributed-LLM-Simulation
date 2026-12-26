"""Sets up and runs one home for people who do not program; SETUP.zh.md is written for them.

sh homes.sh new NAME [--reachable ADDRESS:PORT] [--only-pass]   makes keys, gets the programs
sh homes.sh card | moved ADDRESS:PORT | add | secret NAME | remove NAME              the other homes
sh homes.sh start | stop | check | ask [--home NAME]

"add", "secret" and "ask" let the user type cards, secrets and questions when they run, because
the terminal keeps the commands themselves in a file outside this folder.

Everything is in the folder of this file. Settings and secrets are in data/, for the owner only.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import platform
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "two_computers")]
import home  # noqa: E402
import second  # noqa: E402

DATA, YGG = HERE / "data", HERE / "yggstack"
NETWORK_PORT, OWN, MODEL, SOCKS = 18700, 18701, 18702, 18703  # the last three on 127.0.0.1
YGGSTACK = "https://github.com/yggdrasil-network/yggstack/releases/download/1.0.7/yggstack-"
YGGSTACK_FOR = {
    ("Darwin", "arm64"): (
        "darwin-arm64",
        "7d6a41ff251fc5544d32fa9e755ae86539f92cb9649b19aa5d30dbe682a9819d",
    ),
    ("Linux", "x86_64"): (
        "linux-amd64-static",
        "148bcd928b70ad383e08081f341d7cb1e54d4c5dc444804b79d794a30d7c6555",
    ),
    ("Linux", "aarch64"): (
        "linux-arm64-static",
        "75513a28938a10cf77afa95f1f86d9f460cc9d3238ca0e37bbae142322f4b448",
    ),
}
NAME = r"[a-z][a-z0-9]{0,19}"
OUTSIDE = r"(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+):[1-9][0-9]{0,4}"
LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # none that looks like another
CARD = rf"homes1,({NAME}),([0-9a-f]{{64}}),({OUTSIDE})?,(home|pass)"


def write(name, text):
    path = DATA / name
    path.touch(mode=0o600)
    path.write_text(text)


def load():
    if not (DATA / "homes.json").exists():
        sys.exit("这里还没有设置。请先运行：sh homes.sh new 名字")
    return json.loads((DATA / "homes.json").read_text())


def save(me):
    write("homes.json", json.dumps(me, indent=1))


def address(key):
    """The Yggdrasil address that belongs to a key (AddrForKey in yggdrasil-go)."""
    bits = "".join(f"{255 - b:08b}" for b in bytes.fromhex(key))
    ones = len(bits) - len(bits.lstrip("1"))
    rest = int(bits[ones + 1 :][:112], 2).to_bytes(14, "big")
    return socket.inet_ntop(socket.AF_INET6, bytes([2, ones]) + rest)


def outside(text, kind):
    """Whether this is an address and port that a home of this kind can be reached at."""
    port = int(text.rpartition(":")[2]) if re.fullmatch(OUTSIDE, text) else 0
    return 0 < port < 65536 and (kind == "pass" or port not in (OWN, MODEL, SOCKS))


def yggstack(*what):
    done = subprocess.run([YGG, *what], env={"HOME": str(DATA)}, capture_output=True, check=True)
    return done.stdout.decode().strip()


def new(args):
    if (DATA / "homes.json").exists() and load()["homes"]:
        sys.exit("这里已经加上了别家的名片，不能再改。要改的话，请先用 remove 去掉每一家。")
    if not re.fullmatch(NAME, args.name):
        sys.exit("名字只能用小写英文字母和数字，以字母开头，最多 20 个。")
    kind = "pass" if args.only_pass else "home"
    if args.reachable and not outside(args.reachable, kind):
        sys.exit("--reachable 后面要写成 地址:18700 这样。")
    if args.only_pass and not args.reachable:
        sys.exit("只转送数据的电脑必须能从外面连到，请加上 --reachable 地址:18700。")
    print("正在下载需要的程序……")
    ending, digest = YGGSTACK_FOR[platform.system(), platform.machine()]
    second.fetch(YGGSTACK + ending, digest, YGG)
    YGG.chmod(0o700)
    if not args.only_pass:
        print("正在下载模型（约 0.5 GB，可能要几分钟）……")
        second.say = lambda text: None
        second.fetch_llama()
    DATA.mkdir(mode=0o700, exist_ok=True)
    if not (DATA / "homes.json").exists():  # else only the name or the address is corrected
        write("ygg.json", yggstack("-genconf", "-json"))
        write("user.key", secrets.token_hex(32))
    key = yggstack("-useconffile", str(DATA / "ygg.json"), "-publickey")
    me = {"name": args.name, "key": key, "reachable": args.reachable or ""}
    save(me | {"kind": kind, "homes": {}})
    print("设置好了。")
    card(args)


def in_fours(text):
    return "-".join(text[i : i + 4] for i in range(0, len(text), 4))


def card(args):
    me = load()
    print("这是你的名片，里面没有密码。请把下面这一行发给其他每一家：\n")
    print(f"homes1,{me['name']},{me['key']},{me['reachable']},{me['kind']}")
    print(f"\n核对码（打电话时念给对方听）：{in_fours(me['key'][:16])}")


def moved(args):
    """The outside address of this home has changed; its key stays."""
    me = load()
    if not me["reachable"] or not outside(args.address, me["kind"]):
        sys.exit("只有能从外面连到的那一家才用这个命令，后面写成 地址:18700 这样。")
    save(me | {"reachable": args.address})
    card(args)
    print("\n请其他每一家用这张新名片再运行一次 add，然后大家都重新启动。")


def add(args):
    """Nothing is saved before the letters that the other home reads aloud have been typed."""
    me = load()
    found = re.fullmatch(CARD, input("把收到的名片粘贴在这里，然后按回车：").strip())
    if not found:
        sys.exit("这张名片不完整。请让对方重新发一次，整行复制。")
    name, key, reachable, kind = found.groups()
    # No real key begins with 128 zero bits; address() would not know what to do with it.
    if key.startswith("0" * 32) or (reachable and not outside(reachable, kind)):
        sys.exit("这张名片不对。请让对方重新发一次，整行复制。")
    if name == me["name"] or key == me["key"]:
        sys.exit("这是你自己的名片，或者对方用了和你一样的名字。")
    if any(h["key"] == key for n, h in me["homes"].items() if n != name):
        sys.exit("这张名片和另一家的一样。")
    if name in me["homes"] and me["homes"][name]["key"] != key:
        sys.exit(f"已经有另一个 {name}。如果它重新安装过，请先运行：sh homes.sh remove {name}")
    if name not in me["homes"]:
        print(f"这张名片写的是 {name}。请打电话给它，让它念出自己的核对码。")
        if re.sub(r"[\s-]", "", input("输入听到的 16 个字，然后按回车：")).lower() != key[:16]:
            sys.exit("核对码不一样，所以没有加上。先再听一遍，再试一次；还是不一样，\n"
                     "名片就可能被人换过了：不要继续，请对方换一种方式重新发。")  # fmt: skip
    me["homes"][name] = {"key": key, "reachable": reachable or "", "kind": kind}
    save(me)
    print(f"加上了 {name}。")
    if "pass" not in (kind, me["kind"]):
        print(f"下一步，和它约定共同的密码：sh homes.sh secret {name}")
    print("程序如果正在运行，请停下再启动一次，改动才有用。")


def check_letters(code, *names):
    """Four letters that show a mistake in a secret, or that it is meant for other homes."""
    digest = hashlib.sha256(",".join([*sorted(names), code]).encode()).digest()
    return "".join(LETTERS[b % len(LETTERS)] for b in digest[:4])


def secret(args):
    """The first of the two names makes the secret; the other one gets it. The only command that
    shows a secret, about 99 bits, short enough to be read aloud."""
    me, name = load(), args.name
    if name not in me["homes"] or "pass" in (me["kind"], me["homes"][name]["kind"]):
        sys.exit(f"{name} 不需要密码，或者还没有加上它的名片。")
    file = DATA / f"{name}.secret"
    if me["name"] < name:
        if not file.exists():
            write(file.name, "".join(secrets.choice(LETTERS) for _ in range(20)))
        code = file.read_text()
        print(f"这是你和 {name} 两家的密码。打电话念给它听，不要让别人知道：\n")
        print(in_fours(code + check_letters(code, me["name"], name)))
        return
    print(f"请 {name} 运行 sh homes.sh secret {me['name']}，把得到的密码念给你听。")
    given = re.sub(r"[\s-]", "", input("输入密码，然后按回车：")).lower()
    code = given[:20]
    if len(given) != 24 or given[20:] != check_letters(code, me["name"], name):
        sys.exit("这个密码不对：少了或错了几个字，或者是给另外两家用的。什么都没有改。")
    write(file.name, code)
    print("记下了。程序如果正在运行，请停下再启动一次。")


def remove(args):
    me = load()
    if not me["homes"].pop(args.name, None):
        sys.exit(f"没有叫 {args.name} 的一家。")
    save(me)
    (DATA / f"{args.name}.secret").unlink(missing_ok=True)
    print(f"去掉了 {args.name}。请停下程序再启动一次；在那以前它还能用你的电脑。")


def settings(me):
    """Writes the settings of Yggstack and home.py; the latter are None for "pass"."""
    port = me["reachable"].rpartition(":")[2]
    if port and not me["homes"]:
        sys.exit("还不能启动：没有加上任何一家的名片，那样谁都可以连进来。请先运行 add。")
    ygg = json.loads((DATA / "ygg.json").read_text()) | {
        "Listen": [f"tls://{'[::]' if '[' in me['reachable'] else '0.0.0.0'}:{port}"] * bool(port),
        "AllowedPublicKeys": [h["key"] for h in me["homes"].values()],
        "Peers": [
            f"tls://{h['reachable']}?key={h['key']}&maxbackoff=15s"
            for h in me["homes"].values()
            if h["reachable"]
        ],
        "MulticastInterfaces": [],
        "AdminListen": f"unix://{DATA / 'ygg.sock'}",
        "IfName": "none",
        "NodeInfoPrivacy": True,
    }
    write("ygg.json", json.dumps(ygg))
    config = {
        "name": me["name"],
        "port": OWN,
        "model": "homes",
        "model_server": f"http://127.0.0.1:{MODEL}",
        "socks_port": SOCKS,
        "most_at_once": 2,
        "most_answer_tokens": 1000,
        "records": str(DATA / "records.jsonl"),
        "homes": [
            {"name": n, "secret_file": f"{n}.secret", "url": url(h)}
            for n, h in me["homes"].items()
            if (DATA / f"{n}.secret").exists()
        ],
    }
    write("config.json", json.dumps(config))


def url(other):
    return f"http://[{address(other['key'])}]:{NETWORK_PORT}"


def start(args):
    me = load()
    settings(me)
    commands = {"yggstack": [YGG, "-useconffile", DATA / "ygg.json"]}
    if me["kind"] == "home":
        commands["yggstack"] += ["-socks", f"127.0.0.1:{SOCKS}"]
        commands["yggstack"] += ["-remote-tcp", f"{NETWORK_PORT}:127.0.0.1:{OWN}"]
        server = next((HERE / "llama").rglob("llama-server"))
        two = ["--parallel", "2", "--ctx-size", "8192"]
        commands["model"] = second.llama(server, HERE / "model.gguf", MODEL) + two
        commands["home"] = [sys.executable, "-I", HERE / "home.py", DATA / "config.json"]
    ports = [] if me["kind"] == "pass" else [OWN, MODEL, SOCKS]
    ports += [int(p) for p in me["reachable"].rpartition(":")[2:] if p]
    for port in ports:
        if not second.is_free(port):
            sys.exit(f"已经在运行了，或者另一个程序占用了端口 {port}。\n"
                     "如果没有别的窗口在运行它，请先运行 sh homes.sh stop，再启动。")  # fmt: skip
    (DATA / "ygg.sock").unlink(missing_ok=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(DATA)}
    env["HOMES_USER_KEY_FILE"] = str(DATA / "user.key")

    def end(*_):
        raise KeyboardInterrupt

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, end)
    running, mine = {}, None
    try:
        for name, command in commands.items():
            write(f"log-{name}.txt", "")
            with open(DATA / f"log-{name}.txt", "ab") as log:
                running[name] = subprocess.Popen(
                    list(map(str, command)),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
        mine = " ".join(str(p.pid) for p in running.values())
        write("running", mine)
        print("正在启动。要停止，请按 Control 和 C。这个窗口要一直开着。\n", flush=True)
        time.sleep(3)
        said = None
        while True:
            for name, process in running.items():
                if process.poll() is not None:
                    sys.exit(f"{name} 停了，所以全部停下。原因在 data/log-{name}.txt 的最后几行。")
            told = [text for _, text in asyncio.run(look(me))]
            if told != said:
                print(time.strftime("%H:%M:%S"), *told, sep="\n  ", flush=True)
            said = told
            time.sleep(10)
    except KeyboardInterrupt:
        print("\n停下了。")
    finally:
        for process in running.values():
            process.kill()
        for process in running.values():
            process.wait()
        # After "stop" the next start may already have written its own numbers.
        with contextlib.suppress(FileNotFoundError):
            if (DATA / "running").read_text() == mine:
                (DATA / "running").unlink()


def stop(args):
    """Ends what a start left that was itself ended by force."""
    file = DATA / "running"
    for number in file.read_text().split() if file.exists() else ():
        told = subprocess.run(["ps", "-o", "args=", "-p", number], capture_output=True, text=True)
        if f"{HERE}/" in told.stdout:  # the number may belong to another program by now
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(number), signal.SIGKILL)
    file.unlink(missing_ok=True)
    print("都停下了。")


async def look(me):
    """[(whether it works, what to tell)] about the parts of this home and the other homes."""
    out = []
    try:
        reader, writer = await asyncio.open_unix_connection(DATA / "ygg.sock")
        writer.write(b'{"request":"getPeers"}')
        peers = json.loads(await asyncio.wait_for(reader.read(), 3))["response"]["peers"]
        writer.close()
    except (OSError, ValueError, TimeoutError):
        return [(False, "没有在运行。请先运行 sh homes.sh start，并让那个窗口开着。")]
    up = {p["key"] for p in peers or () if p["up"]}
    if me["reachable"]:
        out.append((bool(up), f"连到这台电脑的有 {len(up)} 家。"))
    for name, other in me["homes"].items():
        if other["reachable"] and other["key"] in up:
            out.append((True, f"连到了 {name}（{other['reachable']}）。"))
        elif other["reachable"]:
            out.append((False, f"连不到 {name}（{other['reachable']}）：见说明“连不上时”。"))
    if not me["reachable"] and not any(h["reachable"] for h in me["homes"].values()):
        out.append((False, "还没有加上那台能从外面连到的电脑的名片。"))
    if me["kind"] == "pass":
        return out
    async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
        for text, port, path, key in (
            ("自己的模型", MODEL, "/health", ""),
            ("自己的程序", OWN, "/v1/models", (DATA / "user.key").read_text().strip()),
        ):
            try:
                reply = await client.get(
                    f"http://127.0.0.1:{port}{path}", headers=home.Home._bearer(key)
                )
                good = reply.status_code == 200
            except httpx.HTTPError:
                good = False
            out.append((good, f"{text}：{'正常' if good else '没有回答（刚启动时要等一会儿）'}。"))
    others = [n for n, h in me["homes"].items() if h["kind"] == "home"]
    return out + list(await asyncio.gather(*(look_at(me, name) for name in others)))


async def look_at(me, name):
    if not (DATA / f"{name}.secret").exists():
        return False, f"{name}：还没有共同的密码。请运行 sh homes.sh secret {name}"
    try:
        async with through(name) as client:
            reply = await client.get(f"{url(me['homes'][name])}/homes/room")
        if reply.status_code == 401:
            return False, f"{name}：连到了，但是它不接受密码。请两家都再做一次“约定密码”。"
        room = "有空位" if reply.json()["room"] else "现在没有空位，或者模型还没有启动好"
        return True, f"{name}：正常，{room}。"
    except (httpx.HTTPError, ValueError, LookupError):
        return False, f"{name}：连不到。它可能没有启动，或者没有加上你的名片。"


def through(name):
    """Requests to another home, with the secret of the two."""
    way = home.ThroughSocks(SOCKS, httpx.Limits())
    # Without trust_env=False a proxy of this computer would get the secret.
    return httpx.AsyncClient(
        transport=way,
        headers=home.Home._bearer((DATA / f"{name}.secret").read_text().strip()),
        timeout=httpx.Timeout(60, connect=8),
        trust_env=False,
        follow_redirects=False,
    )


def check(args):
    told = asyncio.run(look(load()))
    print(*(f"{'[好]' if good else '[不行]'} {text}" for good, text in told), sep="\n")
    sys.exit(not all(good for good, _ in told))


async def ask(args):
    me, number = load(), uuid.uuid4().hex
    if args.home and not (args.home in me["homes"] and (DATA / f"{args.home}.secret").exists()):
        sys.exit(f"没有叫 {args.home} 的一家，或者还没有和它约定密码。")
    text = input("请输入你的问题，然后按回车：").encode(errors="ignore").decode().strip()
    if not text:
        sys.exit("没有问题，什么都没有发出去。")
    print()
    if args.home:
        client, to = through(args.home), f"{url(me['homes'][args.home])}/homes/answer"
    else:
        key = home.Home._bearer((DATA / "user.key").read_text().strip())
        client = httpx.AsyncClient(headers=key, timeout=60, trust_env=False)
        to = f"http://127.0.0.1:{OWN}/v1/chat/completions"
    data = {"messages": [{"role": "user", "content": text}], "stream": True}
    try:
        async with (
            client,
            client.stream("POST", to, json=data, headers={"x-homes-request": number}) as reply,
        ):
            if reply.status_code != 200:
                sys.exit("现在没有空位，请过一会儿再试。" if reply.status_code in (429, 503)
                         else "没有得到回答。请运行 sh homes.sh check")  # fmt: skip
            async for event in home.events(reply, 10_000_000):
                if event == b"[DONE]":
                    break
                for choice in home._parsed(event)["choices"] if event else ():
                    print((choice.get("delta") or {}).get("content") or "", end="", flush=True)
            else:
                raise home.Lost("ended early")
            number = reply.headers.get("x-homes-request", number)
    except (httpx.HTTPError, home.Lost, home.Refused):
        sys.exit("\n没有得到完整的回答：连接断了，或者程序没有在运行。请运行 sh homes.sh check")
    by = args.home
    if not by:
        await asyncio.sleep(0.5)  # the record is written after the answer
        rows = map(json.loads, (DATA / "records.jsonl").read_text().splitlines())
        by = next((r["answers"][-1]["home"] for r in rows if r["id"] == number), "?")
    print(f"\n\n（回答的是 {by}。）")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="sh homes.sh")
    commands = parser.add_subparsers(dest="command", required=True)
    made = {n: commands.add_parser(n) for n in
            ("new", "card", "add", "secret", "remove", "moved", "start", "stop", "check",
             "ask")}  # fmt: skip
    for name, what in (("new", "name"), ("secret", "name"), ("remove", "name"),
                       ("moved", "address")):  # fmt: skip
        made[name].add_argument(what)
    made["new"].add_argument("--reachable")
    made["new"].add_argument("--only-pass", action="store_true")
    made["ask"].add_argument("--home")
    args = parser.parse_args()
    try:
        done = globals()[args.command](args)
        if asyncio.iscoroutine(done):
            asyncio.run(done)
    except (EOFError, KeyboardInterrupt):
        sys.exit("\n停下了。")
    except (RuntimeError, OSError, httpx.HTTPError, subprocess.CalledProcessError) as failure:
        sys.exit(f"没有成功：{type(failure).__name__}。检查网络和磁盘空间后再试一次。")


if __name__ == "__main__":
    main()
