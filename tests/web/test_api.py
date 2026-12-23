from __future__ import annotations

import asyncio
import json
import shutil
import sys
import time

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from distributed_llm_simulation.application import run_experiment
from distributed_llm_simulation.web.app import create_app
from distributed_llm_simulation.web.drafts import (
    Draft,
    TemplateRequest,
    build_template,
    parse_draft,
    profile_directory,
)
from distributed_llm_simulation.web.results import RunStore, envelope, shortened


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "runs")) as c:
        yield c


def template(client, name="pipeline", **parameters):
    response = client.post("/api/templates", json={"template": name, "parameters": parameters})
    assert response.status_code == 200, response.text
    return response.json()


def wait_for(client, jid):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + jid).json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.03)
    pytest.fail("worker did not finish")


def test_catalog_preview_and_exact_patches(client):
    catalog = client.get("/api/catalog").json()
    assert len(catalog["templates"]) == 5 and len(catalog["profiles"]) == 6
    draft = template(client)
    response = client.post("/api/preview", json=draft)
    assert response.status_code == 200
    assert response.json()["counts"]["activities"] == 6
    edited = client.post(
        "/api/draft/patch",
        json={
            "draft": draft,
            "edits": [
                {
                    "section": "hardware",
                    "path": ["resources", 3, "capacity"],
                    "value": "9007199254740993",
                    "kind": "integer",
                }
            ],
        },
    ).json()
    description = client.post("/api/describe", json=edited)
    assert description.status_code == 200
    assert description.json()["hardware"]["resources"][3]["capacity"] == "9007199254740993"
    assert "9007199254740993" in edited["hardware"]


def test_validation_missing_routes_and_invalid_yaml(client):
    draft = template(client)
    draft["hardware"] = "nodes: [invalid"
    response = client.post("/api/preview", json=draft)
    assert response.status_code == 422 and response.json()["detail"]
    draft = template(client)
    edited = client.post(
        "/api/draft/patch",
        json={
            "draft": draft,
            "edits": [{"section": "hardware", "path": ["routes"], "kind": "json", "value": "[]"}],
        },
    ).json()
    response = client.post("/api/preview", json=edited)
    assert response.status_code == 422 and "NO_ROUTE" in response.text
    assert (
        client.post(
            "/api/templates", json={"template": "pipeline", "profile": "../secret"}
        ).status_code
        == 422
    )
    assert client.get("/api/not-an-endpoint").status_code == 404
    assert (
        client.post("/api/jobs", json=draft, headers={"Origin": "https://example.org"}).status_code
        == 403
    )


def test_a_shortened_plan_says_what_it_left_out():
    step = {"id": "a", "input_replica_ids": [f"r{i}" for i in range(50)], "setup_s": 1}
    plan = {
        "activities": [step, {"id": "b", "output_replica_ids": ["r7"]}],
        "replicas": [{"id": f"r{i}"} for i in range(50)],
    }
    short = shortened(plan, keep=3)
    assert short["activities"][0]["input_replica_ids"] == ["r0", "r1", "r2"]
    assert short["activities"][0]["left_out"] == {"input_replica_ids": 47}
    assert "left_out" not in short["activities"][1]
    assert [r["id"] for r in short["replicas"]] == ["r0", "r1", "r2", "r7"]
    assert len(step["input_replica_ids"]) == 50


def test_worker_cli_equivalence_and_artifacts(client, tmp_path):
    draft = template(client)
    response = client.post("/api/jobs", json=draft)
    assert response.status_code == 202
    job = wait_for(client, response.json()["id"])
    assert job["state"] == "finished", job.get("error")
    assert job["result_status"] == "SUCCESS"
    runs = client.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["makespan_s"] == pytest.approx(0.0091)
    rid = runs[0]["id"]
    detail = client.get("/api/runs/" + rid).json()
    assert detail["label"] == runs[0]["label"] == "CPU → GPU pipeline"
    assert "bounds.json" in detail["artifacts"]
    assert "llm_metrics.json" not in detail["artifacts"]
    assert client.get(f"/api/runs/{rid}/draft").status_code == 200
    assert client.get("/api/jobs/" + job["id"] + "/draft").json()["hardware"]
    assert client.get(f"/api/runs/{rid}/specs").json()["execution"]["activities"]
    brief = client.get(f"/api/runs/{rid}/specs?brief=true").json()
    assert brief["workload"]["requests"] and not brief["workload"]["operators"]
    assert brief["hardware"]["nodes"] and brief["execution"]["activities"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("distributed_llm_simulation.web.results.LARGEST_GRAPHS", 10)
        refused = client.get(f"/api/runs/{rid}/specs")
        assert refused.status_code == 413 and "too large" in refused.json()["detail"]
        assert client.get(f"/api/runs/{rid}/specs?brief=true").status_code == 200
    workload = next(tmp_path.rglob("workload.json"))
    text = workload.read_text()
    workload.write_text(text + " " * 16_000_000)
    refused = client.get(f"/api/runs/{rid}/draft")
    assert refused.status_code == 413 and "too large to edit" in refused.json()["detail"]
    workload.write_text(text)
    assert len(client.get(f"/api/runs/{rid}/timeline?request=r0").json()) == 3
    trace = client.get(f"/api/runs/{rid}/trace?offset=1&limit=2").json()
    assert len(trace["rows"]) == 2 and trace["total"] > 2
    assert client.get(f"/api/runs/{rid}/artifacts/summary.json").status_code == 200
    assert client.get(f"/api/runs/{rid}/artifacts/worker.log").status_code == 404
    assert client.get("/api/runs/missing").status_code == 404
    assert client.get(f"/api/runs/{rid}/trace?limit=0").status_code == 422
    result = run_experiment(*parse_draft(Draft.model_validate(draft)), tmp_path / "reference")
    assert detail["summary"]["metrics"] == result.metrics
    recorded = client.get(f"/api/runs/{rid}/artifacts/trace.jsonl").text
    assert recorded == (tmp_path / "reference/trace.jsonl").read_text()
    curves = client.get(f"/api/runs/{rid}/series").json()
    assert curves["memory_available"] and curves["rates_available"]
    for series in curves["series"]:
        if series["kind"] == "memory":
            assert (
                max(p[1] for p in series["points"])
                == result.metrics["peak_memory_bytes"][series["id"]]
            )
    d = client.get(f"/api/runs/{rid}/draft").json()
    d["config"] = d["config"].replace("resource_changes", "summary")
    short = client.post("/api/jobs", json=d).json()
    assert wait_for(client, short["id"])["state"] == "finished"
    late = client.post("/api/jobs/" + short["id"] + "/cancel", json={}).json()
    assert late["state"] == "finished"
    row = next(
        r for r in client.get("/api/runs").json() if r["directory"] == short["run_directory"]
    )
    unavailable = client.get("/api/runs/" + row["id"] + "/series").json()
    assert not unavailable["memory_available"] and not unavailable["rates_available"]
    assert not unavailable["series"]


def test_cancel_queued_and_running_jobs(client, monkeypatch):
    create, started = asyncio.create_subprocess_exec, []

    async def spawn(*command, **options):
        """A worker that ends only when it is stopped, however slow the machine is."""
        endless = "import time\nwhile True: time.sleep(60)"
        started.append(await create(sys.executable, "-c", endless, **options))
        return started[-1]

    def wait_for_start(count):
        deadline = time.monotonic() + 15
        while len(started) < count:
            assert time.monotonic() < deadline, "worker did not start"
            time.sleep(0.01)

    def cancel(job):
        return client.post("/api/jobs/" + job["id"] + "/cancel", json={}).json()["state"]

    def state(job):
        return client.get("/api/jobs/" + job["id"]).json()["state"]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    draft = template(client)
    running, queued = (client.post("/api/jobs", json=draft).json() for _ in range(2))
    wait_for_start(1)
    assert state(running) == "running" and state(queued) == "queued"
    assert cancel(queued) == "cancelled"
    assert cancel(running) == "cancelled"
    assert started[0].returncode is not None
    # The next job gets the worker, so the queue has passed the cancelled one without a start.
    last = client.post("/api/jobs", json=draft).json()
    wait_for_start(2)
    assert [state(job) for job in (running, queued, last)] == ["cancelled", "cancelled", "running"]
    assert not (client.app.state.jobs.root / queued["run_directory"]).exists()
    assert cancel(last) == "cancelled" and len(started) == 2


def test_restart_marks_tasks_interrupted(tmp_path):
    root = tmp_path / "runs"
    folder = root / ".ui/jobs/old"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(
        json.dumps(
            {"id": "old", "state": "running", "created_at": "2026", "run_directory": "ui-old"}
        )
    )
    with TestClient(create_app(root)) as client:
        assert client.get("/api/jobs/old").json()["state"] == "interrupted"


def test_legacy_partial_and_symlink_safety(tmp_path):
    root = tmp_path / "runs"
    draft = build_template(TemplateRequest(template="pipeline"), profile_directory())
    result = run_experiment(*parse_draft(draft), root / "legacy")
    for name in ("hardware.graph.json", "workload.graph.json"):
        (root / "legacy" / name).unlink()
    store = RunStore(root)
    row = store.scan()[0]
    assert store.specs(row["id"])["hardware"]["name"]
    assert store.detail(row["id"])["summary"]["makespan_s"] == result.makespan_s
    (root / "partial").mkdir()
    (root / "partial/manifest.json").write_text("{}")
    assert any(r["status"] == "INCOMPLETE" for r in store.scan())
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "summary.json").write_text("{}")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    (root / "legacy/manifest.json").unlink()
    (root / "legacy/manifest.json").symlink_to(outside / "summary.json")
    assert all(r["directory"] not in ("legacy", "escape") for r in store.scan())


def test_stored_specs_and_list_rows_follow_the_files(tmp_path):
    root = tmp_path / "runs"
    draft = build_template(TemplateRequest(template="pipeline"), profile_directory())
    run_experiment(*parse_draft(draft), root / "one")
    store = RunStore(root)
    row = store.scan()[0]
    assert row["workload"] == "two_stage_pipeline"
    exported = store.specs(row["id"])
    assert exported["workload"] == parse_draft(draft)[1].model_dump(mode="json")
    # Hand-written files may carry units, which plain JSON reading cannot resolve.
    placement = root / "one/placement.json"
    placement.write_text("op_compute: not-json-but-yaml")
    with pytest.raises(ValueError):
        store.specs(row["id"])
    hardware = yaml.safe_load((root / "one/hardware.resolved.yaml").read_text())
    (root / "one/hardware.resolved.yaml").unlink()
    memory = next(r for r in hardware["resources"] if r["id"] == "ram_capacity")
    memory["capacity"] = "64 GiB"
    (root / "one/hardware.json").write_text(json.dumps(hardware))
    placement.write_text(json.dumps(exported["placement"]))
    resources = store.specs(row["id"])["hardware"]["resources"]
    assert next(r for r in resources if r["id"] == "ram_capacity")["capacity"] == 64 * 2**30
    # A finished run replaces the partial row that an earlier poll remembered.
    summary = json.loads((root / "one/summary.json").read_text())
    (root / "one/summary.json").write_text(json.dumps({**summary, "status": "TRUNCATED"}))
    assert store.scan()[0]["status"] == "TRUNCATED"


def test_envelope_never_shows_an_idle_resource_as_busy():
    # Busy in bursts, idle for a long time, then busy again: each burst ends at zero.
    burst = [[i / 1000, 1 - i % 2] for i in range(1000)]
    points = [*burst, *([9 + t, v] for t, v in burst)]
    sampled = envelope(points, 100)
    assert len(sampled) <= 100

    def held(curve, moment):
        return [v for t, v in curve if t <= moment][-1]

    # Exact outside the slices where the value changes.
    for moment in (1.5, 3, 5, 8.5):
        assert held(points, moment) == held(sampled, moment) == 0
    assert sampled[-1] == points[-1]


def test_a_run_that_disappears_does_not_hide_the_others(tmp_path, monkeypatch):
    for name in ("kept", "gone"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text('{"status": "SUCCESS"}')
    store = RunStore(tmp_path)
    read = RunStore.row

    def row(self, rid, directory, resolved):
        if directory.name == "gone":
            shutil.rmtree(directory)
        return read(self, rid, directory, resolved)

    monkeypatch.setattr(RunStore, "row", row)
    assert [r["directory"] for r in store.scan()] == ["kept"]
    assert len(store.paths) == 1


def test_envelope_preserves_peaks_and_order():
    points = [[i, 999 if i == 333 else i % 20] for i in range(1000)]
    sampled = envelope(points, 100)
    assert max(p[1] for p in sampled) == 999
    assert sampled[0] == points[0] and sampled[-1] == points[-1]
    assert sampled == sorted(sampled)


def test_preview_validates_runtime_config_without_executing(client):
    draft = template(client, name="image")
    edited = client.post(
        "/api/draft/patch",
        json={
            "draft": draft,
            "edits": [
                {
                    "section": "config",
                    "path": ["capacity_processes"],
                    "kind": "json",
                    "value": json.dumps([{"resource_id": "hbm_bw", "points": [[0, 100], [1, 50]]}]),
                }
            ],
        },
    ).json()
    response = client.post("/api/preview", json=edited)
    assert response.status_code == 422
    assert "UNSUPPORTED_DYNAMIC_COMPUTE" in response.text
    assert client.get("/api/runs").json() == []


def test_shutdown_during_subprocess_creation_cleans_up(tmp_path, monkeypatch):
    from distributed_llm_simulation.web.jobs import JobManager

    async def scenario():
        creating, allow_spawn, exited = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Process:
            returncode = None

            def terminate(self):
                self.returncode = -15
                exited.set()

            def kill(self):
                self.terminate()

            async def wait(self):
                await exited.wait()
                return self.returncode

        process = Process()

        async def spawn(*args, **kwargs):
            creating.set()
            await allow_spawn.wait()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        manager = JobManager(tmp_path / "runs")
        draft = build_template(TemplateRequest(template="pipeline"), profile_directory())
        job = manager.submit(draft)
        await manager.start()
        await asyncio.wait_for(creating.wait(), 2)
        stopping = asyncio.create_task(manager.stop())
        await asyncio.sleep(0)
        allow_spawn.set()
        await asyncio.wait_for(stopping, 2)
        assert process.returncode == -15
        assert manager.jobs[job["id"]]["state"] == "interrupted"
        assert not manager.processes

    asyncio.run(scenario())
