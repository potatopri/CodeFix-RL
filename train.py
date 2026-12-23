"""GRPO training with TRL. Single step: the model sees the file and rewrites it."""
import argparse
import asyncio
import re
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from calc_env import make_task
from grader import load
from tasks import EVAL, ISSUE, TEST_FILE, TRAIN


def to_prompt(code):
    return [{"role": "user", "content": (
        f"{ISSUE}\n\ncart.py:\n```python\n{code}```\n\ntest_cart.py:\n```python\n{TEST_FILE}```\n\n"
        "Reply with only the corrected cart.py in a python code block."
    )}]


def extract(text):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else text


class LocalFiles:
    """A folder that stands in for the container. It only reads and writes files."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    async def write(self, path, data):
        (self.folder / path).write_bytes(data)

    async def read(self, path, max_bytes=None):
        return (self.folder / path).read_bytes()


async def verify(task, fixed_code, folder):
    """Verifiers step: create the files, apply the model's fix, get the reward."""
    files = LocalFiles(folder)
    await task.setup(None, files)                       # buggy cart.py + test
    await files.write("cart.py", fixed_code.encode())   # model's fix
    return await task.solved(files)                     # Verifiers reward: 1 or 0


def reward(completions, task_no, **kwargs):
    scores = []
    for completion, n in zip(completions, task_no):
        code = extract(completion[0]["content"])
        result = asyncio.run(verify(make_task(TRAIN[n]), code, "runs/train"))
        # Small credit for a valid but wrong function.
        scores.append(result or (0.1 if load(code) else 0.0))
    return scores


@torch.no_grad()
def evaluate(model, tok, stage):
    was_training = model.training
    model.eval()
    solved = 0
    for t in EVAL:
        inputs = tok.apply_chat_template(
            to_prompt(t["code"]), add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        solved += asyncio.run(verify(make_task(t), extract(text), f"runs/{stage}/{t['id']}"))
    model.train(was_training)
    return solved / len(EVAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    if torch.cuda.is_available():
        model.to("cuda")

    before = evaluate(model, tok, "before")
    print(f"Held-out solve rate before training: {before:.0%}")

    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=reward,
        train_dataset=Dataset.from_list([{"prompt": to_prompt(t["code"]), "task_no": n} for n, t in enumerate(TRAIN)]),
        args=GRPOConfig(
            output_dir="checkpoints",
            max_steps=args.steps,
            learning_rate=5e-6,
            per_device_train_batch_size=8,
            num_generations=4,
            max_completion_length=96,
            logging_steps=5,
            save_steps=25,
            save_total_limit=2,
            bf16=False,
            fp16=False,
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model("trained_model")
    print(f"Held-out solve rate: before {before:.0%}, after {evaluate(trainer.model, tok, "after"):.0%}")


if __name__ == "__main__":
    main()
