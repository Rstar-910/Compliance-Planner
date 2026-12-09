"""`python -m eval.run` -> reports/eval.csv (same as the `evaluate` command)."""
from app.cli import evaluate_main

if __name__ == "__main__":
    evaluate_main()
