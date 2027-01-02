# Stateless SO-101 wall expert

See the [code policy requirements](../../spec.md#code-policy-requirements) and [evaluation instructions](../../spec.md#how-to-evaluate) in the repository root. This experiment runs on the repository’s Home Copy PILOT simulator. It needs no trained weights or robot connection.

From the repository root, on Linux with Python 3.12, uv and Mesa Vulkan, run

```bash
uv sync --frozen --no-install-project
export WALL_SOFTWARE=1
wall=./experiments/home-wall-expert/run
"$wall" evaluate.py build44
WALL_REVISION=218 "$wall" evaluate.py repair --suite repair
```

Read `runs/wall/panel/build44/report.md` and `runs/wall/panel/repair/report.md`. Each label names a new output directory. Set `WALL_RUN` to an absolute output root to relocate the logs. The complete evaluation matrix is opt-in. The [protocol](QUALIFICATION.md) and [metric guide](METRICS.md) describe its criteria.

## Choose a controller

| WALL_REVISION | Purpose |
|---|---|
| 216 | Default for building from reset. Includes the 4+4 example. |
| 218 | Adds correction of an upper cube before shifting its loaded base, with measured contact evidence. |
| 221 | Experimental changes to closure and withdrawal. Its broad evaluation was interrupted. |

[revision.py](revision.py) reads the configuration once. Each saved panel or matrix has a source snapshot with its revision pinned. To use that copy set `FROZEN` to the absolute path of the matching repository checkout, `WALL_RUN` to the original output root and run `bash /absolute/path/to/src/run ...`. Set `WALL_PYTHON` to an absolute Python executable if using an existing environment.

## Query a DAgger label

The launcher puts this directory and the simulator package on the Python path. The following example advances a simulation using the expert.

```python
from environment import WallCopyTask, WallEnvConfig
from expert import Expert
from supervision import label_only

task = WallCopyTask(WallEnvConfig(seed=1016122, heights=(4, 4), tier="strong"))
teacher = Expert()
while not task.done:
    state = task.state()
    result = teacher.decide(state)
    if result.stop:
        task.stop = result.stop
        break
    task.step(result.action, expert=True)
print(task.score.end or task.stop, task.score.ticks)
```

For student-driven DAgger, query `label_only(task.state())` before executing the student command. It returns the five bounded reported targets and the immediate binary close decision, or `None` for a stop. The query does not step the simulator. Use [issue_one](supervision.py) to pair an observation with an executed expert action. Never train on delayed commands, scripted fixture actions, or inspected evaluation cases.

## Where to look

- [expert.py](expert.py) infers each phase from the current snapshot. [telemetry.py](telemetry.py) audits the outputs separately.
- [params.py](params.py), [environment.py](environment.py) and [context.py](context.py) define the randomized task and episode information.
- [delivery.py](delivery.py), [pad.py](pad.py), [side_press.py](side_press.py) and [upper_shift.py](upper_shift.py) plan placements and physical corrections.
- [scoring.py](scoring.py) measures support, alignment, reference integrity and dwell. [evidence.py](evidence.py) checks recorded commands and physical samples.
- [handoffs.py](handoffs.py) uses [fixture_driver.py](fixture_driver.py) only where scripted fault preparation is needed. This historical driver is stateful and must never provide teacher labels.
- [invariance.py](invariance.py) tests exact restarts. [qualification.py](qualification.py) tracks qualification tickets, including failed and interrupted trials.
