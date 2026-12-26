import copy
import json

import pytest
from fastapi.testclient import TestClient

from distributed_llm_simulation.web.app import create_app
from distributed_llm_simulation.web.studies import ENVIRONMENT_VARIABLE, studies_directory

RUN = {"status": "SUCCESS", "command": "uv run example --seed 0"}
STUDY = {
    "schema_version": 1,
    "id": "latency",
    "title": "Latency",
    "question": "How does latency change token time?",
    "status": "example",
    "synthetic_hardware": True,
    "variables": [{"key": "latency_ms", "label": "Latency", "unit": "ms"}],
    "metrics": [{"key": "tpot_s", "label": "TPOT", "unit": "s", "better": "lower"}],
    "series": [{"key": "pipeline", "label": "Pipeline", "role": "candidate"}],
    "thresholds": [
        {"id": "interactive", "label": "Interactive", "limits": [{"metric": "tpot_s", "max": 0.2}]}
    ],
    "charts": [{"id": "main", "title": "T", "kind": "line", "metric": "tpot_s", "x": "latency_ms"}],
    "points": [
        {
            "series": "pipeline",
            "x": {"latency_ms": 20},
            "n_runs": 3,
            "n_success": 2,
            "n_failed": 1,
            "stochastic": True,
            "metrics": {"tpot_s": {"n": 2, "p50": 0.1, "p95": None, "min": 0.1, "max": 0.3}},
            "runs": [
                {**RUN, "seed": 0, "run_dir": "studies/latency/seed0", "tpot_s": 0.1},
                {**RUN, "seed": 1, "run_dir": "studies/latency/seed1", "tpot_s": 0.3},
                {"seed": 2, "run_dir": "../outside", "status": "TRUNCATED", "tpot_s": None},
            ],
        }
    ],
}


@pytest.fixture
def studies(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    runs = tmp_path / "runs"
    (runs / "studies/latency/seed0").mkdir(parents=True)
    (runs / "studies/latency/seed0/summary.json").write_text('{"status": "SUCCESS"}')
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/summary.json").write_text("{}")

    def write(study, name="latency"):
        (root / name).mkdir(exist_ok=True)
        (root / name / "study.json").write_text(json.dumps(study))

    with TestClient(create_app(runs, studies_dir=root)) as client:
        yield client, root, write


def test_no_results_is_an_ordinary_state(tmp_path):
    with TestClient(create_app(tmp_path / "runs", studies_dir=tmp_path / "absent")) as client:
        body = client.get("/api/studies").json()
    assert body["index"] is None and body["studies"] == [] and body["problems"] == []


def test_points_lead_to_stored_runs_only(studies):
    client, _, write = studies
    write(STUDY)
    assert client.get("/api/studies").json()["studies"] == ["latency"]
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    stored, absent, escaping = body["study"]["points"][0]["runs"]
    assert client.get("/api/runs/" + stored["run_id"]).json()["directory"] == stored["run_dir"]
    assert absent["run_id"] is None and escaping["run_id"] is None
    # Values the page shows are passed through, including the missing ones.
    assert stored["tpot_s"] == 0.1 and escaping["tpot_s"] is None
    assert body["study"]["points"][0]["metrics"]["tpot_s"]["p95"] is None


FIGURE = {"value": 100, "unit": "GB/s", "basis": "benchmark", "sources": ["thread"]}
DEVICES = {
    "schema_version": 1,
    "sources": {"thread": {"title": "Thread", "url": "https://example.org/1"}},
    "devices": [
        {"key": "mini", "name": "Mac mini", "parts": [{"label": "All", "bandwidth": FIGURE}]}
    ],
    "checks": [
        {
            "devices": ["mini"],
            "setup": "One",
            "model": "7B",
            "metric": "Decode speed",
            "unit": "token/s",
            "measured": 20,
            "simulated": 19,
            "used_for_calibration": False,
            "sources": ["thread"],
            "run_dir": "studies/latency/seed0",
        }
    ],
}


def test_devices_lead_to_their_sources_and_runs(studies):
    client, root, write = studies
    assert client.get("/api/studies").json()["devices"] is None
    (root / "devices.json").write_text(json.dumps(DEVICES))
    body = client.get("/api/studies").json()
    assert body["problems"] == []
    (check,) = body["devices"]["checks"]
    assert client.get("/api/runs/" + check["run_id"]).status_code == 200

    study = copy.deepcopy(STUDY)
    study["synthetic_hardware"] = False
    write(study)
    (warning,) = client.get("/api/studies/latency").json()["warnings"]
    assert "where its hardware figures come from" in warning
    basis = {"kind": "public_benchmarks", "note": "From a thread.", "devices": ["mini", "lost"]}
    write(study | {"hardware_basis": basis})
    (warning,) = client.get("/api/studies/latency").json()["warnings"]
    assert "does not describe: 'lost'" in warning
    series = [study["series"][0] | {"devices": ["mini", "elsewhere"]}, *study["series"][1:]]
    write(study | {"hardware_basis": basis | {"devices": ["mini"]}, "series": series})
    (warning,) = client.get("/api/studies/latency").json()["warnings"]
    assert warning.endswith("outside the hardware basis: elsewhere")
    assert client.get("/api/runs").json()[0]["study"]["hardware_note"] == "From a thread."


def test_a_series_can_ask_for_a_dashed_line(studies):
    client, _, write = studies
    path = "/api/studies/latency"
    write(STUDY)
    assert client.get(path).json()["study"]["series"][0]["dashed"] is False
    study = copy.deepcopy(STUDY)
    study["series"][0]["dashed"] = True
    write(study)
    body = client.get(path).json()
    assert body["study"]["series"][0]["dashed"] is True
    study["series"][0]["dashed"] = "often"
    write(study)
    assert client.get(path).status_code != 200


def test_a_run_of_several_points_is_described_by_what_they_share(studies):
    client, root, write = studies
    study = copy.deepcopy(STUDY)
    again = copy.deepcopy(study["points"][0])
    (key, value), *_ = again["x"].items()
    again["x"][key] = value + 1
    write(study)
    before = client.get("/api/runs").json()[0]["study"]["where"]
    write(study | {"points": [*study["points"], again]})
    after = client.get("/api/runs").json()[0]["study"]["where"]
    assert len(after) == len(before) - 1
    assert all(w in before and w["value"] != value for w in after)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda f: f.update(basis="assumed"), "assumed without a reason"),
        (lambda f: f.update(sources=[]), "no source for a benchmark figure"),
        (lambda f: f.update(sources=["lost"]), "unknown source 'lost'"),
    ],
)
def test_figures_have_to_say_where_they_come_from(studies, change, message):
    client, root, _ = studies
    file = copy.deepcopy(DEVICES)
    change(file["devices"][0]["parts"][0]["bandwidth"])
    (root / "devices.json").write_text(json.dumps(file))
    body = client.get("/api/studies").json()
    assert body["devices"] and message in body["problems"][0]["message"]


def a_link():
    def of(value, **more):
        return {"value": value, "basis": "measured", "sources": ["thread"], **more}

    return {
        "key": "eth",
        "name": "1 Gbit/s Ethernet",
        "short_name": "1 GbE",
        "group": "Ethernet",
        "values": {
            "wire_delay_s": of(2e-4, unit="s", low=1e-4, high=3e-4),
            "software_delay_s": [of(3e-3, unit="s", program="llama.cpp", includes_wire=False)],
            "rate_send_Bps": of(117.5e6, unit="B/s"),
            "rate_receive_Bps": of(117.5e6, unit="B/s"),
            "duplex": of("full"),
            "medium": of("port"),
            "copies": of("staged"),
            "delay_spread": {"value": None, "note": "Not found."},
            "most_computers": {"value": None, "note": "As many as the switch has ports."},
        },
    }


def links_of(link):
    return {"schema_version": 1, "sources": DEVICES["sources"], "links": [link]}


def test_links_have_the_same_parameters_and_a_study_names_its_own(studies):
    client, root, write = studies
    write(STUDY | {"links": ["eth", "usb"]})
    assert client.get("/api/studies").json()["links"] is None
    (root / "links.json").write_text(json.dumps(links_of(a_link())))
    body = client.get("/api/studies").json()
    assert body["problems"] == []
    (link,) = body["links"]["links"]
    assert link["values"]["rate_send_Bps"]["value"] == 117.5e6
    assert link["values"]["delay_spread"]["value"] is None
    study = client.get("/api/studies/latency").json()
    assert study["study"]["links"] == ["eth", "usb"]
    (warning,) = study["warnings"]
    assert warning == "links.json does not describe: 'usb'"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda v: v["wire_delay_s"].update(basis="assumed"), "assumed without a reason"),
        (lambda v: v["duplex"].update(sources=[]), "no source for a measured value"),
        (lambda v: v["duplex"].update(sources=["lost"]), "unknown source 'lost'"),
        (lambda v: v["medium"].update(basis=None), "does not say where"),
        (lambda v: v["delay_spread"].update(note=None), "no value and no reason"),
        (lambda v: v["software_delay_s"][0].update(high=1e-3), "of llama.cpp: the value lies"),
    ],
)
def test_values_of_a_link_have_to_say_where_they_come_from(studies, change, message):
    client, root, _ = studies
    link = a_link()
    change(link["values"])
    (root / "links.json").write_text(json.dumps(links_of(link)))
    body = client.get("/api/studies").json()
    assert body["links"] and message in body["problems"][0]["message"]


def test_a_link_without_one_of_the_parameters_is_refused(studies):
    client, root, _ = studies
    link = a_link()
    del link["values"]["medium"]
    (root / "links.json").write_text(json.dumps(links_of(link)))
    body = client.get("/api/studies").json()
    assert body["links"] is None and "medium" in body["problems"][0]["message"]


def test_a_source_is_an_ordinary_link(studies):
    client, root, _ = studies
    file = copy.deepcopy(DEVICES)
    file["sources"]["thread"]["url"] = "javascript:alert(1)"
    (root / "devices.json").write_text(json.dumps(file))
    body = client.get("/api/studies").json()
    assert body["devices"] is None and "devices.json" in body["problems"][0]["file"]


def test_a_run_says_if_it_stands_for_several_machines(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    write(study)
    assert client.get("/api/runs").json()[0]["study"]["machines"] is None
    study["points"][0]["runs"][0]["devices_apart"] = 2
    write(study)
    assert client.get("/api/runs").json()[0]["study"]["machines"] == 2


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s["points"][0]["metrics"]["tpot_s"].update(p50=0.15), "p50 is 0.15"),
        (lambda s: s["points"][0]["metrics"]["tpot_s"].update(p95=0.1), "p95 is 0.1"),
        (lambda s: s["points"][0]["metrics"]["tpot_s"].update(n=3), "n is 3"),
        (lambda s: s["points"][0].update(n_failed=0), "do not add up"),
        (lambda s: s["points"][0]["runs"].pop(), "but 2 listed"),
        (lambda s: s["points"][0].update(stochastic=False), "marked deterministic"),
        (lambda s: s["charts"][0].update(x="bandwidth"), "undeclared variable 'bandwidth'"),
        (lambda s: s["points"][0].update(series="other"), "undeclared series 'other'"),
        (lambda s: s["points"].append(s["points"][0]), "several points at the same place"),
        (
            lambda s: (
                s.update(breakdown_of="p50", breakdown_components=[{"key": "net", "label": "N"}]),
                s["points"][0].update(breakdown={"net": 0.05}),
            ),
            "breakdown adds up to 0.05",
        ),
        (
            lambda s: s["charts"][0].update(
                kind="breakdown", reference_lines=[{"y": 1, "label": "Equal"}]
            ),
            "reference lines are not shown",
        ),
        (lambda s: s["charts"][0].update(mark="tpot_s"), "no breakdown, so its mark"),
        (
            lambda s: s["charts"][0].update(
                range={"start": "pipeline", "end": "other", "label": "Works"}
            ),
            "its range needs two series of a line chart",
        ),
        (lambda s: s["charts"][0].update(sort="value"), "no breakdown, so its sort"),
        (
            lambda s: s["charts"][0].update(kind="breakdown", mark="other"),
            "undeclared metric 'other'",
        ),
        (lambda s: s["charts"][0].update(kind="ranking"), "hides how far runs vary"),
        (
            lambda s: (
                s["charts"][0].update(kind="ranking"),
                [p.update(stochastic=False) for p in s["points"]],
                s["points"].append(s["points"][0] | {"x": {"latency_ms": 99}}),
            ),
            "several points at the same place",
        ),
        (lambda s: s.update(id="renamed"), "declares id 'renamed'"),
        (lambda s: s.update(primary_baseline="pipeline"), "undeclared baseline 'pipeline'"),
        (lambda s: s["series"][0].update(compare_with="other"), "undeclared baseline 'other'"),
    ],
)
def test_disagreements_are_reported_not_repaired(studies, change, message):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    change(study)
    write(study)
    body = client.get("/api/studies/latency").json()
    assert any(message in warning for warning in body["warnings"]), body["warnings"]


def test_a_calculated_point_can_say_how_requests_were_grouped(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    calculated = copy.deepcopy(study["points"][0])
    calculated |= {"n_runs": 0, "n_success": 0, "n_failed": 0, "runs": [], "basis": "calculated"}
    calculated |= {"x": {"latency_ms": 40}, "load": {"batch_size": 9, "requests_in_flight": 4}}
    study["points"].append(calculated)
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["study"]["points"][-1]["load"] == {"batch_size": 9, "requests_in_flight": 4}
    calculated["load"]["batch_size"] = 0
    write(study)
    assert "batch_size" in client.get("/api/studies/latency").text


def test_a_chart_can_be_switched_between_settings(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    study["variables"].append({"key": "load", "label": "Requests"})
    (point,) = study["points"]
    study["points"] = [
        point | {"x": {"latency_ms": 20, "load": load}, "runs": point["runs"]}
        for load in ("one", "many")
    ]
    chart = study["charts"][0]
    write(study)
    assert "several points at the same place" in str(client.get("/api/studies/latency").json())
    chart["choose"] = [{"where": {"load": "one"}, "title": "One"}, {"where": {"load": "many"}}]
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    assert body["study"]["charts"][0]["choose"][0]["title"] == "One"
    chart["choose"] += [{"where": {"load": "one", "latency_ms": 5}, "series": ["other"]}]
    chart["choose"] += [{"where": {"load": "many"}}]
    write(study)
    warnings = "; ".join(client.get("/api/studies/latency").json()["warnings"])
    assert "has to name the same variables" in warnings
    assert "the same choice twice" in warnings
    assert "no point and no reason for the choice load=one, latency_ms=5" in warnings
    assert "undeclared series 'other'" in warnings
    chart["choose"] = [
        {"where": {"load": "one"}, "missing": "Too long."},
        {"where": {"load": "none"}, "missing": "Not planned."},
    ]
    write(study)
    (warning,) = client.get("/api/studies/latency").json()["warnings"]
    assert "the choice load=one is called missing but has points" in warning
    chart["kind"] = "ranking"
    write(study)
    assert "choices are not used" in str(client.get("/api/studies/latency").json()["warnings"])


def test_other_values_of_a_point_are_checked_like_the_point(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    stored = {**RUN, "seed": 0, "run_dir": "studies/latency/seed0", "tpot_s": 0.2}
    point = study["points"][0]
    point.update(n_runs=1, n_success=1, n_failed=0, stochastic=False)
    point["metrics"] = {"tpot_s": {"n": 1, "p50": 0.1}}
    point["runs"] = [{**RUN, "seed": 0, "tpot_s": 0.1}]
    slower = {"key": "slower_devices", "metrics": {"tpot_s": {"n": 1, "p50": 0.2}}}
    slower["runs"] = [stored]
    low = {"key": "link_low", "metrics": {"tpot_s": {"n": 0, "p50": 0.3}}, "basis": "calculated"}
    point["also"] = [slower, low]
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    shown = body["study"]["points"][0]["also"]
    assert [v["key"] for v in shown] == ["slower_devices", "link_low"]
    run_id = shown[0]["runs"][0]["run_id"]
    assert client.get(f"/api/runs/{run_id}").json()["study"]["variant"] == "slower_devices"
    slower["metrics"] = {"tpot_s": {"n": 1, "p50": 0.4}, "speed": None}
    point["also"] = [slower, low, {**low, "basis": None}]
    write(study)
    warnings = "; ".join(client.get("/api/studies/latency").json()["warnings"])
    assert "tpot_s p50 is 0.4 but its runs give 0.2 (slower_devices)" in warnings
    assert "undeclared metric 'speed'" in warnings
    assert "given twice" in warnings
    assert "link_low: neither runs nor a calculation" in warnings


def test_another_value_can_say_itself_what_differs(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    point = study["points"][0]
    point.update(n_runs=1, n_success=1, n_failed=0, stochastic=False)
    point["metrics"] = {"tpot_s": {"n": 1, "p50": 0.3}}
    point["runs"] = [{**RUN, "seed": 0, "tpot_s": 0.3}]
    quick = {"key": "link_high", "metrics": {"tpot_s": {"n": 1, "p50": 0.2}}}
    quick["runs"] = [{**RUN, "seed": 0, "run_dir": "studies/latency/seed0", "tpot_s": 0.2}]
    quick |= {"words": "with 1 ms for each message instead of 7", "name": "1 ms a message"}
    point |= {"main_name": "7 ms a message", "also": [quick]}
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    shown = body["study"]["points"][0]
    assert shown["main_name"] == "7 ms a message"
    assert shown["also"][0]["name"] == "1 ms a message"
    run_id = shown["also"][0]["runs"][0]["run_id"]
    place = client.get(f"/api/runs/{run_id}").json()["study"]
    assert place["variant_words"] == quick["words"]
    del quick["name"]
    study["series"][0]["sources"] = [{"title": "A test", "url": "https://example.org/test"}]
    write(study)
    shown = client.get("/api/studies/latency").json()["study"]["series"][0]["sources"]
    assert shown == [{"title": "A test", "url": "https://example.org/test", "note": None}]
    warnings = str(client.get("/api/studies/latency").json()["warnings"])
    assert "'words' and 'name' belong together" in warnings
    point["also"] = []
    study["series"][0].update(assumed_short="not tried here", sources=[])
    write(study)
    assert "'assumed_short' without its reason" in str(
        client.get("/api/studies/latency").json()["warnings"]
    )
    assert "'main_name' without other values" in str(
        client.get("/api/studies/latency").json()["warnings"]
    )


def test_a_point_can_hold_the_other_groupings_of_its_requests(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    point = study["points"][0]
    point.update(n_runs=0, n_success=0, n_failed=0, stochastic=False, runs=[], basis="calculated")
    point.update(metrics={"tpot_s": {"n": 0, "p50": 0.1}}, setting_name="4 batches of 9")
    run = {**RUN, "seed": 0, "run_dir": "studies/latency/seed0", "tpot_s": 0.2}
    other = {"label": "9 batches of 4", "metrics": {"tpot_s": {"n": 1, "p50": 0.2}}, "runs": [run]}
    point["other_settings"] = [other]
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    (shown,) = body["study"]["points"][0]["other_settings"]
    place = client.get(f"/api/runs/{shown['runs'][0]['run_id']}").json()["study"]
    assert place["setting"] == "9 batches of 4"
    other["metrics"] = {"tpot_s": {"n": 1, "p50": 0.4}, "speed": None}
    del point["setting_name"]
    write(study)
    warnings = "; ".join(client.get("/api/studies/latency").json()["warnings"])
    assert "tpot_s p50 is 0.4 but its runs give 0.2 (9 batches of 4)" in warnings
    assert "undeclared metric 'speed'" in warnings
    assert "does not name its own" in warnings


def test_missing_and_composed_points_say_why(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    gap = {"series": "pipeline", "x": {"latency_ms": 5}, "why": "not_run", "reason": "No time."}
    runs = [{**RUN, "seed": 0, "tpot_s": 0.1}, {**RUN, "seed": 0, "ttft_s": 2.0}]
    composed = {
        "series": "pipeline",
        "x": {"latency_ms": 50},
        "n_runs": 2,
        "n_success": 2,
        "n_failed": 0,
        "stochastic": False,
        "composed": "One run gives the first token, the other the rest.",
        "metrics": {"tpot_s": {"n": 1, "p50": 0.1}},
        "runs": runs,
    }
    study["points"].append(composed)
    write(study | {"gaps": [gap]})
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    unset = dict.fromkeys(("words", "reached", "needed", "applies"))
    assert body["study"]["gaps"] == [gap | unset]
    assert body["study"]["points"][1]["composed"].startswith("One run")
    write(study | {"gaps": [gap | {"words": "never cheaper"}]})
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == [] and body["study"]["gaps"][0]["words"] == "never cheaper"
    write(study | {"gaps": [gap | {"words": "never cheaper while it still works"}]})
    assert "a phone has room for 24" in client.get("/api/studies/latency").json()["warnings"][0]
    near = {"reached": 0.944, "needed": 0.95}
    write(study | {"gaps": [gap | near | {"applies": False}]})
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    assert body["study"]["gaps"][0] == gap | unset | near | {"applies": False}
    for wrong in ({"reached": 0.9}, {"needed": 0.95}, {"reached": 0.96, "needed": 0.95}):
        write(study | {"gaps": [gap | wrong]})
        warnings = client.get("/api/studies/latency").json()["warnings"]
        assert "'reached' and 'needed' belong together" in warnings[0]
    composed["stochastic"] = True
    write(study | {"gaps": [gap | {"x": {"latency_ms": 20}}, gap | {"series": "other"}]})
    warnings = "; ".join(client.get("/api/studies/latency").json()["warnings"])
    assert "Gap pipeline (latency_ms=20): there is a point" in warnings
    assert "Gap other (latency_ms=5) refers to undeclared series 'other'" in warnings
    assert "not from several without chance" in warnings
    write(study | {"gaps": [gap | {"why": "forgotten"}]})
    assert client.get("/api/studies/latency").status_code != 200


@pytest.fixture
def tradeoff():
    study = copy.deepcopy(STUDY)
    measured = {"speed": 5.0, "speed_slow": 4.0, "tpot_s": 0.1}
    slow = {**RUN, "run_dir": "studies/latency/seed0", "speed_slow": 4.0}
    study["metrics"] += [
        {"key": key, "label": key, "unit": "token/s", "better": "higher"}
        for key in ("speed", "speed_slow")
    ]
    study["limiters"] = [{"key": "delay", "label": "Delay"}]
    study["points"] = [
        {
            "series": "pipeline",
            "x": {"latency_ms": 20},
            "n_runs": 1,
            "n_success": 1,
            "n_failed": 0,
            "stochastic": False,
            "metrics": {key: {"n": 1, "p50": value} for key, value in measured.items()},
            "runs": [{**RUN, "speed": 5.0, "tpot_s": 0.1}],
            "slow_runs": [slow],
            "limited_by": "delay",
        },
        {
            "series": "pipeline",
            "x": {},
            "n_runs": 0,
            "n_success": 0,
            "n_failed": 0,
            "stochastic": False,
            "metrics": {"speed": {"n": 0, "p50": 9.0}},
            "runs": [],
            "basis": "published",
        },
    ]
    study["charts"] = [
        {
            "id": "main",
            "title": "T",
            "kind": "tradeoff",
            "x": "speed",
            "metric": "tpot_s",
            "curves": "latency_ms",
            "slow": {"x": "speed_slow", "metric": "tpot_s"},
            "reference_lines": [{"x": 5, "label": "Enough"}],
        }
    ]
    return study


def test_a_tradeoff_leads_to_the_runs_on_slower_devices(studies, tradeoff):
    client, _, write = studies
    write(tradeoff)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    point = body["study"]["points"][0]
    assert point["runs"][0]["run_id"] is None
    assert point["slow_runs"][0]["run_id"] is not None
    place = client.get("/api/runs").json()[0]["study"]
    assert place["series"] == "Pipeline" and place["slow"] is True


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s["charts"][0].update(x="latency_ms"), "undeclared metric 'latency_ms'"),
        (lambda s: s["charts"][0].update(curves="speed"), "undeclared variable 'speed'"),
        (lambda s: s["charts"][0]["slow"].update(metric="other"), "undeclared metric 'other'"),
        (lambda s: s["points"][0].update(limited_by_slow="rain"), "undeclared limiter 'rain'"),
        (lambda s: s["points"][0]["slow_runs"][0].update(speed_slow=3.0), "p50 is 4 but"),
        (lambda s: s["points"][1].update(runs=[RUN], n_runs=1), "called published but"),
        (lambda s: s["points"][0].update(basis="calculated"), "called calculated but"),
        (lambda s: s["points"].append(s["points"][0]), "several points at the same place"),
        (lambda s: s["charts"][0]["reference_lines"][0].update(y=1), "needs one position"),
        (
            lambda s: s["charts"][0]["reference_lines"][0].update(sources=["web"]),
            "has no source: web",
        ),
        (
            lambda s: s["charts"][0].update(kind="line", x="latency_ms"),
            "no tradeoff, so its curves",
        ),
    ],
)
def test_a_tradeoff_reports_what_does_not_fit(studies, tradeoff, change, message):
    client, _, write = studies
    change(tradeoff)
    write(tradeoff)
    warnings = client.get("/api/studies/latency").json()["warnings"]
    assert any(message in warning for warning in warnings), warnings


def test_unfinished_runs_may_rank_as_slowest_and_leave_an_interval_open(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    # Of 0.1, 0.3 and one unfinished run, the middle one is 0.3.
    study["points"][0]["metrics"]["tpot_s"].update(
        p50=0.3, ci=[{"statistic": "p95", "level": 0.95, "low": 0.1, "high": None}]
    )
    write(study)
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    assert body["study"]["points"][0]["metrics"]["tpot_s"]["ci"][0]["high"] is None


def test_runs_of_another_simulation_name_their_method(studies):
    client, _, write = studies
    write(STUDY)
    assert client.get("/api/studies/latency").json()["study"]["simulation"] is None
    study = copy.deepcopy(STUDY)
    for run in study["points"][0]["runs"]:
        del run["run_dir"]
    method = {"name": "Request-level simulation", "note": "Each request is one job."}
    write(study | {"simulation": method})
    body = client.get("/api/studies/latency").json()
    assert body["warnings"] == []
    assert body["study"]["simulation"] == method
    assert [r["run_id"] for r in body["study"]["points"][0]["runs"]] == [None] * 3
    write(study | {"simulation": {"name": "Request-level simulation"}})
    assert client.get("/api/studies/latency").status_code != 200


def test_a_mean_is_checked_against_its_runs(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    summary = study["points"][0]["metrics"]["tpot_s"]
    summary.update(p50=None, mean=0.2)
    write(study)
    assert client.get("/api/studies/latency").json()["warnings"] == []
    summary["mean"] = 0.25
    write(study)
    (warning,) = client.get("/api/studies/latency").json()["warnings"]
    assert "mean is 0.25 but its runs give 0.2" in warning


def test_a_range_of_the_runs_holds_as_many_as_it_says(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    study["series"][0]["measured"] = "One run of the program."
    runs = [{"seed": i, "status": "SUCCESS", "tpot_s": 0.01 * i} for i in range(1, 101)]
    point = study["points"][0]
    point.update(n_runs=100, n_success=100, n_failed=0, stochastic=True, runs=runs)

    def warnings(low, high):
        most = {"statistic": "runs", "level": 0.95, "low": low, "high": high}
        point["metrics"] = {"tpot_s": {"n": 100, "mean": 0.505, "ci": [most]}}
        write(study)
        body = client.get("/api/studies/latency").json()
        assert body["study"]["series"][0]["measured"] == "One run of the program."
        return body["warnings"]

    assert warnings(0.03, 0.98) == []
    (message,) = warnings(0.4, 0.6)
    assert "tpot_s should have 95% of its runs between 0.4 and 0.6 but has 21 of 100" in message


def test_a_share_counts_unfinished_runs_as_misses(studies):
    client, _, write = studies
    study = copy.deepcopy(STUDY)
    study["metrics"].append(
        {"key": "within_tolerable", "label": "Within limits", "unit": "share", "better": "higher"}
    )
    point = study["points"][0]
    point.update(n_runs=300, n_success=295, n_failed=5)
    point["runs"] = [
        {**RUN, "seed": i, "tpot_s": 0.1, "within_tolerable": int(i >= 10)} for i in range(295)
    ] + [
        {"seed": 295 + i, "status": "TRUNCATED", "tpot_s": None, "within_tolerable": 0}
        for i in range(5)
    ]
    share = {"n": 300, "mean": 285 / 300, "p50": None}
    point["metrics"] = {"tpot_s": {"n": 295, "p50": 0.1}, "within_tolerable": share}

    def warnings():
        write(study)
        return client.get("/api/studies/latency").json()["warnings"]

    assert warnings() == []
    share.update(n=295, mean=285 / 295)
    wrong = warnings()
    assert len(wrong) == 2 and "n is 295 but its runs give 300" in wrong[0]
    assert "mean is 0.966102 but its runs give 0.95" in wrong[1]
    # A value of one finished run does not count the unfinished ones.
    share.update(n=300, mean=285 / 300)
    point["metrics"]["tpot_s"]["n"] = 300
    assert "tpot_s n is 300 but its runs give 295" in warnings()[0]


def test_unreadable_files_name_the_field(studies):
    client, root, write = studies
    broken = copy.deepcopy(STUDY)
    del broken["synthetic_hardware"]
    write(broken)
    response = client.get("/api/studies/latency")
    assert response.status_code == 422 and "synthetic_hardware" in response.text
    (root / "index.json").write_text('{"schema_version": 1, "status": "final"}')
    body = client.get("/api/studies").json()
    assert body["index"] is None and "question" in body["problems"][0]["message"]
    assert client.get("/api/studies/missing").status_code == 404


def test_answers_come_from_the_index(studies):
    client, root, _ = studies
    index = {
        "schema_version": 1,
        "status": "pilot",
        "question": "Is it worth it?",
        "questions": [{"id": "Q1", "label": "Usability", "question": "When?", "answer": None}],
    }
    (root / "index.json").write_text(json.dumps(index))
    body = client.get("/api/studies").json()["index"]
    assert body["answer"] is None and body["outcome"] == "open"
    assert body["questions"][0]["confidence"] == "none"
    assert body["questions"][0]["explanations"] == []
    # Whether a text rests on runs has to be stated, not guessed.
    index["questions"][0]["explanations"] = [{"text": "Every hop waits once."}]
    (root / "index.json").write_text(json.dumps(index))
    problem = client.get("/api/studies").json()["problems"][0]
    assert "basis" in problem["message"]
    index["questions"][0]["explanations"][0]["basis"] = "program"
    (root / "index.json").write_text(json.dumps(index))
    body = client.get("/api/studies").json()
    assert body["problems"] == []
    assert body["index"]["questions"][0]["explanations"][0]["basis"] == "program"


def test_directory_choice(tmp_path, monkeypatch):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, str(tmp_path / "from-environment"))
    assert studies_directory() == tmp_path / "from-environment"
    assert studies_directory(tmp_path / "explicit") == tmp_path / "explicit"
    monkeypatch.delenv(ENVIRONMENT_VARIABLE)
    assert studies_directory().parts[-2:] == ("experiments", "results")


def a_map():
    rows = [[1.0, 2.0], [3.0, None]]
    return {
        "devices": "Four",
        "users": 1,
        "basis": "calculated",
        "command": "make map",
        "assumptions": "A switch.",
        "grid": {"x": [1e-6, 0.1], "y": [1e6, 1e10], "layers": rows, "tensor": rows},
        "boundaries": [{"key": "split_change", "points": [[[1e-6, 1e8], [1e-4, 1e10]]]}],
        "points": [{"link": "eth", "x": 2e-4, "y": 1e8, "layers": 2.0, "tensor": 1.0}],
    }


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: None, None),
        (lambda c: c.update(series=["only"]), "needs two series"),
        (lambda c: c.update(maps=[]), "has no map"),
        (lambda c: c["maps"][0]["grid"]["layers"].pop(), "'layers' does not fit the axes"),
        (lambda c: c["maps"][0]["grid"].update(x=[0.1, 1e-6]), "the axes have to rise"),
        (lambda c: c["maps"][0]["points"][0].update(link="lost"), "does not describe: 'lost'"),
    ],
)
def test_a_map_is_checked_without_points_of_the_study(studies, change, message):
    client, root, write = studies
    (root / "links.json").write_text(json.dumps(links_of(a_link())))
    study = copy.deepcopy(STUDY)
    key = study["series"][0]["key"]
    chart = {"id": "map", "title": "Map", "kind": "map", "series": [key, key], "maps": [a_map()]}
    change(chart)
    write(study | {"charts": [*study["charts"], chart]})
    warnings = client.get("/api/studies/latency").json()["warnings"]
    assert any(message in w for w in warnings) if message else warnings == []
