import pytest

from distributed_llm_simulation import SimulationConfig, Simulator
from distributed_llm_simulation.compiler.execution import ActivitySpec, ExecutionPlan
from distributed_llm_simulation.spec import HardwareSpec


@pytest.fixture
def run():
    hardware = HardwareSpec(name="work-invariants", resources=(), nodes=())
    plan = ExecutionPlan(
        activities=(
            ActivitySpec(id="first", kind="compute", total_work=1, work_unit="s"),
            ActivitySpec(id="later", kind="compute", total_work=1, work_unit="s", release_s=2),
        )
    )
    return Simulator(hardware)._prepare(plan)


@pytest.mark.parametrize("max_sim_time", [1.5, 3])
def test_detects_corrupt_work_before_start(run, max_sim_time):
    run.config = SimulationConfig(max_sim_time=max_sim_time)
    run.states["later"].remaining_work = 0
    with pytest.raises(AssertionError, match="later: work changed before start"):
        run.run()


def test_detects_corrupt_work_after_completion(run, monkeypatch):
    complete = run.complete

    def corrupt_after_complete(aid):
        complete(aid)
        if aid == "first":
            run.states[aid].remaining_work = 0.5

    monkeypatch.setattr(run, "complete", corrupt_after_complete)
    with pytest.raises(AssertionError, match="first: invalid completed activity"):
        run.run()


def test_checks_conservation_before_normalizing_finished_work(run, monkeypatch):
    complete = run.complete

    def corrupt_before_complete(aid):
        run.states[aid].served -= 0.5
        complete(aid)

    monkeypatch.setattr(run, "complete", corrupt_before_complete)
    with pytest.raises(AssertionError, match="first: work is not conserved"):
        run.run()


def test_detects_invalid_running_state(run, monkeypatch):
    emit = run.emit

    def corrupt_at_start(event_type, aid=None, **fields):
        emit(event_type, aid, **fields)
        if event_type == "ACTIVITY_STARTED":
            run.states[aid].state = "WAITING"

    monkeypatch.setattr(run, "emit", corrupt_at_start)
    with pytest.raises(AssertionError, match="first: invalid running state WAITING"):
        run.run()
