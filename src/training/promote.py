"""Promote the challenger to champion (D-006).

The decision is a person's: they compare the test numbers of challenger and champion (the
test_expected_cost and test_macro_f1 tags in the registry) and start the Promote workflow. This
command does no comparison: it moves champion to whatever is challenger, and refuses when there is
no challenger, when it was never tested or never passed its staging deploy (D-023), or when it
already is the champion. The new champion gets a previous_champion tag, the version to go back to
if it has to be rolled back.

Promoting does not deploy: the Deploy workflow starts after it and delivers the champion to VM3
(D-022). If that deploy fails, --rollback moves champion back to the version it replaced, so MLflow
never names a champion that VM3 does not serve. Deploy also records staging results here: --staged
after the challenger passed on VM2, --unstaged after it failed there.

Usage (needs MLFLOW_TRACKING_URI):

    python -m src.training.promote
    python -m src.training.promote --rollback
    python -m src.training.promote --staged 12 --image localhost:5001/flight-api:<sha>
    python -m src.training.promote --unstaged 12
"""

import argparse

from src.training import tracking


def main(argv: list[str] | None = None) -> str:
    """Promote the challenger, undo the last promotion, or record a staging result. Returns the version acted on."""
    parser = argparse.ArgumentParser(description="Promote the challenger to champion, or roll that back.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rollback", action="store_true",
                        help="move champion back to the version it replaced (after a failed deploy)")
    action.add_argument("--staged", metavar="VERSION", help="record that VERSION passed its staging deploy")
    action.add_argument("--unstaged", metavar="VERSION", help="record that VERSION failed its staging deploy")
    parser.add_argument("--image", help="with --staged: the API image the version passed with")
    args = parser.parse_args(argv)
    if args.staged or args.unstaged:
        if args.staged and not args.image:
            parser.error("--staged needs --image")
        version = args.staged or args.unstaged
        tracking.mark_staged(version, args.image if args.staged else None)
        print(f"{tracking.REGISTERED_MODEL} v{version} "
              + (f"passed staging with {args.image}." if args.staged else "failed staging: not promotable."))
        return version
    if args.rollback:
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
