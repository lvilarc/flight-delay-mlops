"""Promote the challenger to champion (D-006).

The decision is a person's: they compare the test numbers of challenger and champion (the
test_expected_cost and test_macro_f1 tags in the registry) and start the Promote workflow. This
command does no comparison: it moves champion to whatever is challenger, and refuses when there is
no challenger, when it was never tested, or when it already is the champion. The new champion gets
a previous_champion tag, the version to go back to if it has to be rolled back.

Promoting does not deploy: delivering the champion to the API is a separate step (D-020).

Usage (needs MLFLOW_TRACKING_URI):

    python -m src.training.promote
"""

from src.training import tracking


def main() -> str:
    """Move champion to the challenger and print what changed. Returns the new champion version."""
    new, previous = tracking.promote_challenger()
    print(f"{tracking.REGISTERED_MODEL} v{new} is now {tracking.CHAMPION_ALIAS} "
          f"(previous: {f'v{previous}' if previous else 'none'}).")
    return new


if __name__ == "__main__":
    main()
