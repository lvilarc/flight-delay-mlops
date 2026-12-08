"""Promote the challenger to champion (D-006).

The decision is a person's: they compare the test numbers of challenger and champion (the
test_expected_cost and test_macro_f1 tags in the registry) and start the Promote workflow. This
command does no comparison: it moves champion to whatever is challenger, and refuses when there is
no challenger, when it was never tested, or when it already is the champion. The new champion gets
a previous_champion tag, the version to go back to if it has to be rolled back.

Promoting does not deploy: the Deploy workflow starts after it and delivers the champion to VM3
(D-022). If that deploy fails, --rollback moves champion back to the version it replaced, so MLflow
never names a champion that VM3 does not serve.

Usage (needs MLFLOW_TRACKING_URI):

    python -m src.training.promote
    python -m src.training.promote --rollback
"""

import argparse

from src.training import tracking


def main(argv: list[str] | None = None) -> str:
    """Promote the challenger (or, with --rollback, undo the last promotion). Returns the champion version."""
    parser = argparse.ArgumentParser(description="Promote the challenger to champion, or roll that back.")
    parser.add_argument("--rollback", action="store_true",
                        help="move champion back to the version it replaced (after a failed deploy)")
    if parser.parse_args(argv).rollback:
        back, failed = tracking.rollback_champion()
        print(f"{tracking.REGISTERED_MODEL} v{back} is {tracking.CHAMPION_ALIAS} again; "
              f"v{failed} is back to {tracking.CHALLENGER_ALIAS}.")
        return back
    new, previous = tracking.promote_challenger()
    print(f"{tracking.REGISTERED_MODEL} v{new} is now {tracking.CHAMPION_ALIAS} "
          f"(previous: {f'v{previous}' if previous else 'none'}).")
    return new


if __name__ == "__main__":
    main()
