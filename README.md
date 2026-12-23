# calculateTotal RL project

| File | Purpose |
|---|---|
| tasks.py | Buggy variants (training and held-out) |
| grader.py | Runs the tests and returns the reward |
| calc_env.py | Verifiers agent: inspect, edit, test, reward |
| train.py | Model fixes, Verifiers checks, TRL updates weights |

## Train (free Colab or Kaggle GPU, Python 3.11+)

    unzip calc_rl.zip && cd calc_rl
    pip install -r requirements-train.txt
    python test_project.py
    python train.py --steps 100

In a notebook cell, put `!` before commands and use `%cd calc_rl`.

## Run the agent (your computer, needs Docker)

    pip install -e .
    vf-validate calc-env --runtime.type docker
    export MY_API_KEY=...
    vf-run calc-env -m MODEL_NAME -n 3 \
      --env.agent.harness.id bash --env.agent.runtime.type docker \
      --client.base-url PROVIDER_URL --client.api-key-var MY_API_KEY

## Limits

- Training is single-step: the file is in the prompt and the model rewrites it.
  It does not learn tool use. The Verifiers agent covers the multi-step loop.
- The grader accepts only simple arithmetic, so it suits this task family only.
- The task is easy. If the "before" solve rate is already high, GRPO has little to
  improve; add harder bugs before drawing conclusions.

After training, the fixed files are in runs/before/ and runs/after/.
