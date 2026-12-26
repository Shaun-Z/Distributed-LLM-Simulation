"""prototype/homes/homes.py: cards, secrets and settings of a home. No downloads, no network."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
PROGRAM = Path(__file__).resolve().parents[2] / "prototype" / "homes"
sys.path.insert(0, str(PROGRAM))
import home as H  # noqa: E402
import homes as M  # noqa: E402

KEYS = {name: f"{n:x}" * 64 for n, name in enumerate(("anna", "ben", "carl"), 10)}


def person(folder, monkeypatch, name, reachable="", kind="home"):
    monkeypatch.setattr(M, "DATA", folder / name)
    if not M.DATA.exists():
        M.DATA.mkdir(mode=0o700)
        M.write("ygg.json", json.dumps({"PrivateKey": "private"}))
        me = {"name": name, "key": KEYS[name], "reachable": reachable, "kind": kind, "homes": {}}
        M.save(me)


def card(name, reachable="", kind="home"):
    return f"homes1,{name},{KEYS[name]},{reachable},{kind}"


def typed(monkeypatch, *lines):
    """What the user types; asking for more than that is an error."""
    lines = list(lines)
    monkeypatch.setattr("builtins.input", lambda _: lines.pop(0))
    return lines


def add(monkeypatch, text):
    """The card, and the letters that the other home reads aloud."""
    typed(monkeypatch, text, text.split(",")[2][:16] if text.count(",") > 2 else "")
    M.add(None)


def test_the_address_that_yggstack_makes_from_a_key():
    """Taken from what Yggstack 1.0.7 says about these keys."""
    for key, address in (
        ("bbe5d6c31a23ada3099fde4ec453364fbc557cf7ceebab03ef90c5100079115c",
         "200:8834:5279:cbb8:a4b9:ecc0:4362:7759"),
        ("756da57ad567dbb344be9b13c0a5eaf0d9d58b279ce4a0afeaaae3cea666f508",
         "201:2a49:6a14:aa60:9132:ed05:93b0:fd68"),
        ("ae997b5112daf86d357bc7b8df49dd51b430deef08795e6a2e7687b55d708407",
         "200:a2cd:95d:da4a:f25:9508:708e:416c"),
    ):  # fmt: skip
        assert M.address(key) == address


def test_the_most_zeros_that_a_card_may_begin_with():
    """By hand: 127 zeros (7f), then the first one is left out and the rest is inverted."""
    assert M.address("0" * 31 + "1" + "f" * 32) == "27f::"


def test_ports_that_cannot_be_used(tmp_path, monkeypatch):
    for port, home, relay in ((18700, 1, 1), (65535, 1, 1), (65536, 0, 0), (18702, 0, 1)):
        assert M.outside(f"203.0.113.5:{port}", "home") == bool(home)
        assert M.outside(f"203.0.113.5:{port}", "pass") == bool(relay)
    assert not M.outside("203.0.113.5", "home")
    person(tmp_path, monkeypatch, "anna", "203.0.113.5:18700")
    with pytest.raises(SystemExit):
        M.moved(Namespace(address="203.0.113.5:18701"))


@pytest.mark.parametrize(
    ("end", "whole"),
    [
        (b"data: [DONE]\n\n", True),
        (b"", False),
        (b'data: {"error": {"message": "x"}}\n\n', False),
        (b'data: {"homes_refused": 400}\n\n', False),
    ],
)
def test_only_a_whole_answer_is_called_an_answer(tmp_path, monkeypatch, capsys, end, whole):
    person(tmp_path, monkeypatch, "ben")
    add(monkeypatch, card("anna"))
    M.write("anna.secret", "a" * 20)
    text = b'data: {"choices": [{"delta": {"content": "blue"}}]}\n\n' + end
    asked = []

    def answer(request):
        asked.append(request.headers["authorization"])
        assert json.loads(request.content)["messages"][0]["content"] == "why"
        return M.httpx.Response(200, stream=M.httpx.ByteStream(text))

    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")  # must not be used
    monkeypatch.setattr(M.home, "ThroughSocks", lambda *_: M.httpx.MockTransport(answer))
    question = Namespace(home="anna")
    typed(monkeypatch, "why\udce5")  # half a character is left out
    if whole:
        M.asyncio.run(M.ask(question))
    else:
        with pytest.raises(SystemExit) as stopped:
            M.asyncio.run(M.ask(question))
        assert "没有得到完整的回答" in str(stopped.value)
    shown = capsys.readouterr().out
    assert "blue" in shown and ("回答的是 anna" in shown) == whole
    assert asked == ["Bearer " + "a" * 20]
    M.write("x.secret", "a" * 20)
    with pytest.raises(SystemExit):  # not one of the homes, though the file exists
        M.asyncio.run(M.ask(Namespace(home="../ben/x")))
    assert len(asked) == 1


def test_a_reachable_home_without_a_list_does_not_start(tmp_path, monkeypatch):
    for name, kind in (("anna", "home"), ("ben", "pass")):
        person(tmp_path, monkeypatch, name, "203.0.113.5:18700", kind)
        monkeypatch.setattr(M.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
        with pytest.raises(SystemExit) as stopped:
            M.start(None)
        assert "还不能启动" in str(stopped.value)
        assert "Listen" not in json.loads((M.DATA / "ygg.json").read_text())


@pytest.mark.parametrize("reachable", ["", "203.0.113.5:18700"])
def test_it_does_not_start_beside_another_program(tmp_path, monkeypatch, reachable):
    person(tmp_path, monkeypatch, "anna", reachable)
    add(monkeypatch, card("ben"))
    monkeypatch.setattr(Path, "rglob", lambda *_: iter(["llama-server"]))
    monkeypatch.setattr(M.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    asked = []
    monkeypatch.setattr(M.second, "is_free", lambda port: asked.append(port) or len(asked) < used)
    for used in range(1, 5 if reachable else 4):
        asked.clear()
        with pytest.raises(SystemExit) as stopped:
            M.start(None)
        assert f"占用了端口 {asked[-1]}" in str(stopped.value) and len(asked) == used
    assert asked == [18701, 18702, 18703, 18700][:used]


def test_settings_of_both_programs(tmp_path, monkeypatch, capsys):
    person(tmp_path, monkeypatch, "anna", "203.0.113.5:18700")
    add(monkeypatch, card("ben"))
    add(monkeypatch, card("carl"))
    M.secret(Namespace(name="ben"))
    line = capsys.readouterr().out.split()[-1]
    M.settings(M.load())
    ygg = json.loads((M.DATA / "ygg.json").read_text())
    assert ygg["Listen"] == ["tls://0.0.0.0:18700"] and ygg["Peers"] == []
    assert ygg["AllowedPublicKeys"] == [KEYS["ben"], KEYS["carl"]]
    assert ygg["PrivateKey"] == "private" and ygg["MulticastInterfaces"] == []
    config = H.Config.load(M.DATA / "config.json")
    assert [h["name"] for h in config.homes] == ["ben"]  # no secret with carl yet
    assert config.listen == "127.0.0.1" and config.most_at_once == 2

    person(tmp_path, monkeypatch, "ben")
    add(monkeypatch, card("anna", "203.0.113.5:18700"))
    monkeypatch.setattr("builtins.input", lambda _: line)
    M.secret(Namespace(name="anna"))
    shown = capsys.readouterr().out
    M.settings(M.load())
    ygg = json.loads((M.DATA / "ygg.json").read_text())
    assert ygg["Listen"] == []  # only the reachable home lets anybody in
    assert ygg["Peers"] == [f"tls://203.0.113.5:18700?key={KEYS['anna']}&maxbackoff=15s"]
    a, b = (tmp_path / "anna" / "ben.secret").read_text(), (M.DATA / "anna.secret").read_text()
    assert a == b == H.read_secret(M.DATA / "anna.secret") and a not in shown
    for file in (*M.DATA.iterdir(), *(tmp_path / "anna").iterdir()):
        assert file.stat().st_mode & 0o077 == 0


def test_a_wrong_secret_is_refused(tmp_path, monkeypatch, capsys):
    def told(name):
        capsys.readouterr()
        M.secret(Namespace(name=name))
        return capsys.readouterr().out.split()[-1]

    person(tmp_path, monkeypatch, "anna")
    add(monkeypatch, card("ben"))
    add(monkeypatch, card("carl"))
    good, of_ben = told("carl"), told("ben")
    assert good == told("carl") and good != of_ben and re.fullmatch("([a-z2-9]{4}-){5}.{4}", good)
    person(tmp_path, monkeypatch, "carl")
    add(monkeypatch, card("anna"))
    other = good.replace(good[0], "x" if good[0] != "x" else "y")
    swapped = good[5:10] + good[:5] + good[10:]
    for bad in (good[:-1], good[1:], good + "a", of_ben, other, swapped, ""):
        monkeypatch.setattr("builtins.input", lambda _, bad=bad: bad)
        with pytest.raises(SystemExit) as stopped:
            M.secret(Namespace(name="anna"))
        assert good[:4] not in str(stopped.value) and not (M.DATA / "anna.secret").exists()
    heard = good.upper().replace("-", " ")
    monkeypatch.setattr("builtins.input", lambda _: heard)
    M.secret(Namespace(name="anna"))
    assert H.read_secret(M.DATA / "anna.secret") == good.replace("-", "")[:20]


def test_both_see_the_same_letters_of_a_card(tmp_path, monkeypatch, capsys):
    person(tmp_path, monkeypatch, "ben")
    M.card(None)
    shown = capsys.readouterr().out
    person(tmp_path, monkeypatch, "anna")
    for wrong in ("", "bbbb-bbbb-bbbb-bbbc", "bbbb", "b" * 17, KEYS["carl"][:16]):
        typed(monkeypatch, card("ben"), wrong)
        with pytest.raises(SystemExit) as stopped:
            M.add(None)
        assert "没有加上" in str(stopped.value) and M.load()["homes"] == {}
    # The right letters are not shown here: they have to come from the other home.
    assert "bbbb-bbbb-bbbb-bbbb" in shown and "bbbb-bbbb" not in capsys.readouterr().out
    typed(monkeypatch, card("ben"), "BBBB bbbb-bbbbbbbb ")
    M.add(None)
    assert M.load()["homes"]["ben"]["key"] == KEYS["ben"]


def test_the_own_name_can_be_corrected_until_a_card_is_added(tmp_path, monkeypatch, capsys):
    person(tmp_path, monkeypatch, "ben")
    monkeypatch.setattr(M, "YGG", tmp_path / "yggstack")
    M.YGG.touch()
    monkeypatch.setattr(M.second, "fetch", lambda *a: None)
    monkeypatch.setattr(M.second, "fetch_llama", lambda: None)
    monkeypatch.setattr(M, "yggstack", lambda *what: KEYS["ben"])
    before = (M.DATA / "ygg.json").read_text()
    M.new(Namespace(name="dora", reachable=None, only_pass=False))
    assert f"homes1,dora,{KEYS['ben']},,home" in capsys.readouterr().out
    assert (M.DATA / "ygg.json").read_text() == before
    add(monkeypatch, card("anna"))
    with pytest.raises(SystemExit):
        M.new(Namespace(name="emil", reachable=None, only_pass=False))
    assert M.load()["name"] == "dora"


def test_an_empty_question_is_not_sent(tmp_path, monkeypatch):
    person(tmp_path, monkeypatch, "ben")
    typed(monkeypatch, "  ")
    with pytest.raises(SystemExit) as stopped:
        M.asyncio.run(M.ask(Namespace(home=None)))
    assert "没有问题" in str(stopped.value)


def test_stop_leaves_other_programs_alone(tmp_path, monkeypatch):
    person(tmp_path, monkeypatch, "anna")
    foreign = subprocess.Popen(["sleep", "60"])
    mine = [sys.executable, "-c", "import time; time.sleep(60)", str(M.HERE / "x")]
    left = subprocess.Popen(mine)
    # A folder beside this one whose name begins the same.
    beside = subprocess.Popen([*mine[:-1], f"{M.HERE}2/x"])
    M.write("running", f"{foreign.pid} {beside.pid} {left.pid}")
    M.stop(None)
    assert left.wait(5) == -9 and foreign.poll() is None and beside.poll() is None
    for other in (foreign, beside):
        other.kill()
        other.wait()


def test_stop_goes_on_when_a_program_has_just_ended(tmp_path, monkeypatch):
    person(tmp_path, monkeypatch, "anna")
    M.write("running", "1111 2222")
    told = Namespace(stdout=f"{M.HERE}/yggstack")
    monkeypatch.setattr(M.subprocess, "run", lambda *a, **k: told)
    ended = []

    def kill(number, _):
        ended.append(number)
        raise ProcessLookupError

    monkeypatch.setattr(M.os, "kill", kill)
    M.stop(None)
    assert ended == [1111, 2222] and not (M.DATA / "running").exists()


def test_cards_that_are_refused(tmp_path, monkeypatch):
    person(tmp_path, monkeypatch, "anna")
    good = card("ben", "203.0.113.5:18700")
    for bad in (
        good[:-1],
        good.replace("ben", "../ben"),
        good.replace("ben", "Ben"),
        good.replace("ben", "anna"),
        good.replace(KEYS["ben"], KEYS["anna"]),
        good.replace(KEYS["ben"], KEYS["ben"][:-1]),
        good.replace(":18700", ":18700?key=x"),
        good.replace("203.0.113.5", "x@203.0.113.5"),
        good + "\n" + good,
        good.replace(":18700", ":65536"),
        good.replace(KEYS["ben"], "0" * 64),
        good.replace(KEYS["ben"], "0" * 32 + "f" * 32),
    ):
        with pytest.raises(SystemExit):
            add(monkeypatch, bad)
        assert M.load()["homes"] == {}
    add(monkeypatch, f"  {good}\n")
    with pytest.raises(SystemExit):  # somebody else calls themselves ben
        add(monkeypatch, good.replace(KEYS["ben"], KEYS["carl"]))
    with pytest.raises(SystemExit):  # the same home under another name
        add(monkeypatch, good.replace("ben", "carl"))
    typed(monkeypatch, good.replace("203.0.113.5", "203.0.113.6"))
    M.add(None)  # it has moved; the key is the one that was confirmed, so no letters are asked for
    assert M.load()["homes"]["ben"]["reachable"] == "203.0.113.6:18700"


def test_a_home_that_leaves_is_forgotten(tmp_path, monkeypatch):
    person(tmp_path, monkeypatch, "anna", "203.0.113.5:18700")
    add(monkeypatch, card("ben"))
    add(monkeypatch, card("carl"))
    M.secret(Namespace(name="ben"))
    M.remove(Namespace(name="ben"))
    M.settings(M.load())
    assert json.loads((M.DATA / "ygg.json").read_text())["AllowedPublicKeys"] == [KEYS["carl"]]
    assert not (M.DATA / "ben.secret").exists()
    M.remove(Namespace(name="carl"))
    with pytest.raises(SystemExit):  # nobody is left, so anybody could come in
        M.settings(M.load())


def test_only_a_reachable_home_can_give_a_new_address(tmp_path, monkeypatch, capsys):
    person(tmp_path, monkeypatch, "ben")
    with pytest.raises(SystemExit):
        M.moved(Namespace(address="203.0.113.6:18700"))
    person(tmp_path, monkeypatch, "anna", "203.0.113.5:18700")
    with pytest.raises(SystemExit):
        M.moved(Namespace(address="203.0.113.6"))
    M.moved(Namespace(address="203.0.113.6:18700"))
    assert card("anna", "203.0.113.6:18700") in capsys.readouterr().out


def test_every_download_has_a_checksum():
    script = (PROGRAM / "homes.sh").read_text()
    kinds, sums = re.findall(r"kind=(\S+)", script), re.findall(r"sum=([0-9a-f]{64}) ;;", script)
    assert len(kinds) == len(sums) == 3 and "--require-hashes" in script
    assert all(len(digest) == 64 for _, digest in M.YGGSTACK_FOR.values())
