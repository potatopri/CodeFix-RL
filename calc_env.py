"""Multi-step agent environment: inspect, edit, test, get rewarded."""
import verifiers.v1 as vf

from grader import passes
from tasks import EVAL, ISSUE, TEST_FILE


class CalcData(vf.TaskData):
    code: str


class CalcTask(vf.Task[CalcData]):
    async def setup(self, trace, runtime):
        await runtime.write("cart.py", self.data.code.encode())
        await runtime.write("test_cart.py", TEST_FILE.encode())

    @vf.reward
    async def solved(self, runtime) -> float:
        # Graded outside the agent's container, so it cannot tamper with the tests.
        try:
            code = (await runtime.read("cart.py", max_bytes=2000)).decode()
        except Exception:
            return 0.0
        return float(passes(code))

    async def validate(self, runtime) -> bool:
        a, b = self.data.code.split("(")[1].split(")")[0].split(", ")
        return passes(f"def calculateTotal({a}, {b}):\n    return {a} * {b}\n")


def make_task(t, config=None) -> CalcTask:
    """One bug-fix task. Used by both the agent run and train.py."""
    data = CalcData(
        id=t["id"],
        code=t["code"],
        prompt=f"{ISSUE}\nInspect the files, edit cart.py, then run `python3 test_cart.py`.",
        image="python:3.12-slim",
        network=vf.NetworkPolicyConfig(allow=[]),
    )
    return CalcTask(data, config)


class CalcTaskset(vf.Taskset[CalcTask]):
    def load(self):
        for t in EVAL:
            yield make_task(t, self.config.task)


__all__ = ["CalcTaskset"]
