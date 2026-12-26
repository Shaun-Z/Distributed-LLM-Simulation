"""Follows prototype/homes/SETUP.zh.md from empty folders: three people, simulated routers.

    setup_trial.py FOLDER install          # step 1, with the real downloads (2 GB for all three)
    setup_trial.py FOLDER run [--relay]    # all other steps, in the closed network, about a minute

Every command is taken from the page; only names, addresses and pasted lines are replaced. FOLDER
must be new for ``install``; ``run`` starts with what ``install`` left and can be repeated.
With --relay no home can be reached from outside, but a computer that only passes data on.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOMES = HERE.parent / "homes"
sys.path.insert(0, str(HERE))
import network  # noqa: E402

PAGE = (HOMES / "SETUP.zh.md").read_text()
BLOCKS = [block.strip() for block in re.findall(r"```sh\n(.*?)```", PAGE, re.S)]
(UNPACK, NEW, NEW_OPEN, ADD, SECRET, PASTE, START, START_AGAIN, ASK, ASK_HOME, CHECK, DELETE,
 INSTALL_RELAY, START_RELAY) = BLOCKS  # fmt: skip
PEOPLE = {"anna": 21, "ben": 31, "carl": 32, "relay": 22}
OUTSIDE = {name: f"203.0.{PEOPLE[name]}.2:18700" for name in ("anna", "relay")}
QUESTION = "天空为什么是蓝色的？"


def shell(folder, command, **more):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(folder), "LANG": "C.UTF-8"}
    return ["sh", "-c", f"set -e; {command}"], {"cwd": folder, "env": env, "text": True, **more}


def install(top):
    top.mkdir(mode=0o700)

    def one(name):
        folder = top / name
        file = folder / ("homes.tar.gz" if name == "relay" else "Downloads/homes.tar.gz")
        file.parent.mkdir(parents=True)
        # The command for the person who invites; it is in prototype/homes/README.md.
        subprocess.run(
            ["tar", "-czf", file, "-C", HOMES, "homes.sh",
             "homes.py", "home.py", "SETUP.zh.md", "-C", HOMES.parent / "two_computers",
             "second.py", "requirements.txt"], check=True)  # fmt: skip
        steps = f"{UNPACK}\n{NEW_OPEN if name == 'anna' else NEW.replace('ben', name)}"
        steps = INSTALL_RELAY if name == "relay" else steps
        steps = steps.replace("203.0.113.5:18700", OUTSIDE.get(name, ""))
        command, more = shell(folder, steps, capture_output=True)
        done = subprocess.run(command, **more)
        return f"$ {name}\n{done.stdout}{done.stderr}"

    with ThreadPoolExecutor(4) as pool:
        print(*pool.map(one, PEOPLE), sep="\n")
    print({name: sorted(p.name for p in (top / name).iterdir()) for name in PEOPLE})


def run(top, relay):
    os.umask(0o077)
    names = ["relay", "ben", "carl"] if relay else ["anna", "ben", "carl"]
    # The page is followed again from step 2: no cards and secrets yet.
    for name in names:
        data = top / name / "homes" / "data"
        me = json.loads((data / "homes.json").read_text())
        (data / "homes.json").write_text(json.dumps(me | {"homes": {}}))
        for file in data.glob("*.secret"):
            file.unlink()
    kinds = {name: "open" if name in OUTSIDE else "new" for name in names}
    homes = {name: network.Home(PEOPLE[name], kind) for name, kind in kinds.items()}
    internet = network.Internet(list(homes.values()), delay_ms=30)
    begin, seen = time.monotonic(), []

    top_of = {}

    def do(name, block, paste=None, show=True):
        command, more = shell(top / name / "homes", block)
        process = {**homes, **top_of}[name].start(command, **more, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)  # fmt: skip
        out = process.communicate(paste, timeout=60)[0]
        if show:
            print(f"[{time.monotonic() - begin:.0f} s] {name}$ {block}\n{out}", flush=True)
            seen.append(out)
        return out

    def start(name):
        if name == "relay":  # it goes on in the background, as after logging out
            return do(name, START_RELAY)
        command, more = shell(top / name / "homes", f"exec {START}")
        out = open(top / f"{name}.txt", "w")  # noqa: SIM115
        return homes[name].start(command, **more, stdout=out, stderr=subprocess.STDOUT)

    def stop(name):
        if name == "relay":
            return do(name, "sh homes.sh stop")
        running[name].send_signal(signal.SIGINT)
        running[name].wait(10)

    def expect(what, true):
        print(f"{'ok' if true else 'WRONG'}: {what}\n", flush=True)
        if not true:
            sys.exit(1)

    reachable = names[0]
    # Without internet: once before Python is there, once after it.
    empty = top / "empty"
    shutil.rmtree(empty, ignore_errors=True)
    shutil.copytree(top / "ben" / "homes", empty / "homes", ignore=shutil.ignore_patterns(
        "env", "python", "data", "llama*", "model*", "yggstack"))  # fmt: skip
    top_of = {"empty": homes["ben"]}
    expect("no internet, at first", "没有成功。请检查网络" in do("empty", NEW))
    for part in ("env", "python"):
        (empty / "homes" / part).symlink_to(top / "ben" / "homes" / part)
    expect("no internet, later", "没有成功" in do("empty", NEW))
    expect("without a card it refuses to start", "还不能启动" in do(reachable, START))
    # A name that was copied from the example and is corrected.
    expect("a wrong name", "homes1,dora," in do("ben", NEW.replace("ben", "dora")))
    expect("the right name", "homes1,ben," in do("ben", NEW))
    shown = {name: do(name, "sh homes.sh card", show=False) for name in names}
    cards = {name: text.split("\n\n")[1] for name, text in shown.items()}
    letters = {name: text.split("：")[-1].strip() for name, text in shown.items()}
    for name in names:
        for other in names:
            if other != name:
                if name == "ben":  # the letters of another home, as for a card that was changed
                    told = do(name, ADD, f"{cards[other]}\n{letters[name]}\n")
                    expect("wrong letters", "没有加上" in told and "homes1," not in told)
                    saved = json.loads((top / "ben/homes/data/homes.json").read_text())["homes"]
                    expect("the card is not saved", other not in saved)
                told = do(name, ADD, f"{cards[other]}\n{letters[other]}\n", show=name == "ben")
                expect(f"{name} has added {other}", f"加上了 {other}" in told)
    expect("a card that is cut", "不完整" in do("ben", ADD, cards["carl"][:-3] + "\n"))
    pairs = [(a, b) for a in names for b in names if a < b and "relay" not in (a, b)]
    lines = []
    for a, b in pairs:
        lines.append(do(a, SECRET.replace("ben", b), show=False).split()[-1])
        cut = do(b, PASTE.replace("anna", a), lines[-1][:-1] + "\n", show=a == pairs[0][0])
        expect("a secret without its last letter", "这个密码不对" in cut)
        do(b, PASTE.replace("anna", a), lines[-1] + "\n", show=a == pairs[0][0])
    listen = "import socket, time; s = socket.create_server(('127.0.0.1', 18702)); time.sleep(99)"
    other = homes["ben"].start(["python3", "-I", "-c", listen])
    time.sleep(0.5)
    expect("a port in use", "占用了端口 18702" in do("ben", START))
    other.kill()
    other.wait()
    running = {name: start(name) for name in names}
    ready = time.monotonic() + 60  # the page says about half a minute
    while time.monotonic() < ready:
        time.sleep(2)
        shown = [
            (top / f"{n}.txt").read_text().rpartition("\n  连")[2] for n in names if n != "relay"
        ]
        if all("正常" in x and "没有回答" not in x and "空位，或" not in x for x in shown):
            break
    for name in names:
        expect(f"all is well at {name}", "[不行]" not in do(name, CHECK))
    expect("own answer", "回答的是 ben" in do("ben", ASK.partition("\n")[2], f"{QUESTION}\n"))
    other = names[2] if relay else "anna"
    told = do("ben", ASK_HOME.replace("anna", other), f"{QUESTION}\n")
    expect("answer of another home", f"回答的是 {other}" in told)
    expect("a second start", "已经在运行了" in do("ben", START))
    # One home is asked to leave, by the one that lets the others in.
    do(reachable, "sh homes.sh remove carl")
    stop(reachable)
    running[reachable] = start(reachable)
    time.sleep(20)
    told = do("carl", CHECK)
    expect("a home that was removed is not let in", f"连不到 {reachable}" in told)
    told = do("ben", CHECK)
    expect("the others still are", f"连到了 {reachable}" in told)
    # In one home the model ends; in another one everything but its programs is ended by force.
    model = (top / "carl/homes/data/running").read_text().split()[1]
    os.kill(int(model), signal.SIGKILL)
    # It looks every 10 s, and looking takes up to 14 s when other homes do not answer.
    killed = time.monotonic()
    running["carl"].wait(40)
    print(f"the rest ended {time.monotonic() - killed:.1f} s later")
    expect("a program that ends", "model 停了" in (top / "carl.txt").read_text())
    running["ben"].kill()
    running["ben"].wait()
    expect("start after a crash", "sh homes.sh stop" in do("ben", START))
    do("ben", "sh homes.sh stop")
    expect("the page starts it the same way later", START_AGAIN.endswith(f"\n{START}"))
    running["ben"] = start("ben")
    time.sleep(5)
    expect("start after stop", "[不行] 没有在运行" not in do("ben", CHECK))
    for name in names:
        if name != "carl":
            stop(name)
    expect("after stopping it says so", "没有在运行" in do("ben", CHECK))
    left = network.run("ps ax -o args")
    left = [x for x in left.splitlines() if re.search("llama-server|yggstack|home.py", x)]
    # What was orphaned by the crash and then ended stays in the list as "defunct": the first
    # process of this closed network, this script, does not collect it. It runs no more.
    print("left:", left)
    expect("no program is left", all("<defunct>" in x for x in left))
    keys = [json.loads((top / n / "homes/data/ygg.json").read_text())["PrivateKey"] for n in names]
    keys += [(top / n / "homes/data/user.key").read_text() for n in names]
    keys += [line.replace("-", "")[:20] for line in lines] + [line[:24] for line in lines]
    written = [p for n in names for p in (top / n / "homes/data").glob("[lr][oe][gc]*")]
    texts = [*seen, *(p.read_text() for p in written)]
    texts += [(top / f"{n}.txt").read_text() for n in names if n != "relay"]
    if relay:
        time.sleep(11)  # it looks every 10 s whether its programs are still there
        texts.append((top / "relay/homes/start.txt").read_text())
        expect("the start in the background ends by itself", "停了" in texts[-1])
    expect("no secret in what was shown or logged", not any(k in t for k in keys for t in texts))
    logged = "".join(p.read_text() for p in written)
    expect("no text of a question in the logs", QUESTION.rstrip("？") not in logged)
    print(
        json.dumps({"all as the page says": True, "internet": internet.end()}, ensure_ascii=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("what", choices=("install", "run"))
    parser.add_argument("--relay", action="store_true")
    args = parser.parse_args()
    top = args.folder.resolve()
    if args.what == "run":
        return network.closed_network(lambda: run(top, args.relay))
    if shutil.disk_usage(top.parent).free < 45e9:
        sys.exit("less than 45 GB free")
    install(top)


if __name__ == "__main__":
    main()
