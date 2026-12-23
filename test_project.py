from grader import passes, score
from tasks import EVAL, TRAIN

GOOD = "def calculateTotal(price, quantity):\n    return price * quantity\n"
assert passes(GOOD) and score(GOOD) == 1.0
assert passes("def calculateTotal(price: float, quantity: int) -> float:\n    return price * quantity\n")
assert not any(passes(t["code"]) for t in TRAIN + EVAL)
assert score("import os\n" + GOOD) == 0.0
assert score("def calculateTotal(a, b):\n    return a.__class__\n") == 0.0
assert score("not python (") == 0.0
print("All checks passed")
