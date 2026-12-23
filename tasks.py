"""Generates variations of the calculateTotal bug."""
import random

BUGS = ["{a} + {b}", "{a} - {b}", "{a} / {b}", "{a}", "{b}", "{a} * {a}", "{a} * {b} + {b}"]
TRAIN_NAMES = [("price", "quantity"), ("unit_price", "qty"), ("cost", "count"), ("p", "q")]
EVAL_NAMES = [("item_price", "item_count"), ("rate", "units")]
ISSUE = "Fix the calculateTotal function. It should multiply price by quantity."


def make(names):
    tasks = []
    for a, b in names:
        for i, bug in enumerate(BUGS):
            code = f"def calculateTotal({a}, {b}):\n    return {bug.format(a=a, b=b)}\n"
            tasks.append({"id": f"{a}-{b}-{i}", "code": code})
    random.Random(0).shuffle(tasks)
    return tasks


TRAIN = make(TRAIN_NAMES)
EVAL = make(EVAL_NAMES)

TEST_FILE = """from cart import calculateTotal

assert calculateTotal(2, 3) == 6
assert calculateTotal(10, 0) == 0
print("tests passed")
"""
