"""`python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5`
(same as the `optimize` command)."""
from app.cli import optimize_main

if __name__ == "__main__":
    optimize_main()
