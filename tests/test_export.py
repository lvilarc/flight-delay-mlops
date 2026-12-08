"""The exported folder is what the API on VM3 loads: an MLflow model plus its version number."""

import mlflow
import pytest

from src.training import export
from tests.test_tracking import model_and_data, register_version, store  # noqa: F401  (fixtures)


def test_exported_folder_serves_the_version_without_mlflow(store, model_and_data, tmp_path):  # noqa: F811
    """The folder has MLmodel and .model_version, and loads like the API loads MODEL_PATH."""
    model, X = model_and_data
    version, _ = register_version(store, model, X)
    out = tmp_path / "export" / "model"
    (out / "stale").mkdir(parents=True)                 # a previous export is replaced

    assert export.main(["--version", version, "--out", str(out)]) == version

    assert (out / "MLmodel").is_file() and not (out / "stale").exists()
    assert (out / ".model_version").read_text().strip() == version
    assert list(mlflow.pyfunc.load_model(str(out)).predict(X)) == list(model.predict(X))


def test_export_needs_a_version_or_an_alias():
    """Which model to export is always explicit."""
    with pytest.raises(SystemExit):
        export.parse_args(["--out", "x"])
    assert export.parse_args(["--alias", "champion", "--out", "x"]).alias == "champion"
