from types import SimpleNamespace

import pytest

from scripts.model_release import (
    promote_candidate,
    restore_champion,
    validate_candidate,
)


class FakeMlflowClient:
    def __init__(
        self,
        *,
        candidate_version="12",
        candidate_status="READY",
        branch="main",
        champion_version="9",
    ):
        self.candidate = SimpleNamespace(
            version=candidate_version,
            status=candidate_status,
            run_id="candidate-run",
        )
        self.challenger = SimpleNamespace(version="12")
        self.champion = SimpleNamespace(version=champion_version)
        self.run = SimpleNamespace(data=SimpleNamespace(tags={"git_branch": branch}))
        self.alias_updates = []

    def get_model_version(self, name, version):
        assert name == "flight-delay"
        return self.candidate

    def get_model_version_by_alias(self, name, alias):
        assert name == "flight-delay"
        if alias == "challenger":
            return self.challenger
        if alias == "champion":
            return self.champion
        raise AssertionError(f"Unexpected alias: {alias}")

    def get_run(self, run_id):
        assert run_id == "candidate-run"
        return self.run

    def set_registered_model_alias(self, name, alias, version):
        self.alias_updates.append((name, alias, version))
        if alias == "champion":
            self.champion = SimpleNamespace(version=version)


def test_validate_candidate_returns_previous_champion_and_run_id():
    client = FakeMlflowClient()

    previous_champion, run_id = validate_candidate(client, "12")

    assert previous_champion == "9"
    assert run_id == "candidate-run"


def test_promote_candidate_checks_previous_champion_before_update():
    client = FakeMlflowClient()

    promote_candidate(client, "12", expected_previous="9")

    assert client.alias_updates == [("flight-delay", "champion", "12")]


def test_promote_candidate_refuses_if_champion_changed_during_preparation():
    client = FakeMlflowClient()

    with pytest.raises(RuntimeError, match="champion changed after release preparation"):
        promote_candidate(client, "12", expected_previous="8")

    assert client.alias_updates == []


def test_restore_champion_only_if_release_version_is_still_champion():
    client = FakeMlflowClient(champion_version="12")

    restore_champion(client, "9", expected_current="12")

    assert client.alias_updates == [("flight-delay", "champion", "9")]


def test_restore_champion_does_not_overwrite_a_newer_promotion():
    client = FakeMlflowClient(champion_version="13")

    with pytest.raises(RuntimeError, match="champion changed during rollback"):
        restore_champion(client, "9", expected_current="12")

    assert client.alias_updates == []


@pytest.mark.parametrize(
    ("client", "version", "message"),
    [
        (FakeMlflowClient(candidate_status="PENDING_REGISTRATION"), "12", "not READY"),
        (FakeMlflowClient(branch="feature/test"), "12", "only models trained from main"),
        (FakeMlflowClient(champion_version="12"), "12", "already the champion"),
        (FakeMlflowClient(), "13", "no longer the current challenger"),
        (FakeMlflowClient(), "latest", "positive integer"),
    ],
)
def test_validate_candidate_rejects_unsafe_release(client, version, message):
    with pytest.raises(ValueError, match=message):
        validate_candidate(client, version)
