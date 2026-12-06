import logging
import os
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.api.schemas import DelayCategory, FlightInstance

logger = logging.getLogger(__name__)

# Valid delay categories defined in the assignment
CLASSES: list[DelayCategory] = ["on_time", "moderate_delay", "severe_delay"]

# Who answered a batch: the loaded model, or the baseline heuristic when there is no model or it failed
PredictionSource = Literal["model", "fallback"]

DEFAULT_MODEL_NAME = "flight-delay"
DEFAULT_MODEL_ALIAS = "champion"
DEFAULT_MODEL_PATH = "artifacts/model"
LEGACY_JOBLIB_PATH = "artifacts/model.joblib"

INT_COLUMNS = ("CRS_DEP_TIME", "CRS_ARR_TIME", "MONTH", "DAY_OF_WEEK", "DAY_OF_MONTH")
FLOAT_COLUMNS = ("CRS_ELAPSED_TIME", "DISTANCE")


class FlightDelayPredictor:
    """Model loader and predictor for flight arrival delay severity.

    Loading precedence:
    1. Explicit `MODEL_URI` or MLflow Model Registry (`MLFLOW_TRACKING_URI` +
       `models:/<MODEL_NAME>@<MODEL_ALIAS>`, defaulting to `flight-delay@champion`).
    2. Exported local MLflow model directory at `MODEL_PATH` (containing `MLmodel`).
    3. Local serialized `.joblib` pipeline at `MODEL_PATH` or `artifacts/model.joblib`.
    4. Domain-informed baseline heuristic fallback (for offline development and unit tests).
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        model_uri: str | None = None,
        tracking_uri: str | None = None,
        model_name: str | None = None,
        model_alias: str | None = None,
    ):
        self.model_uri = model_uri if model_uri is not None else os.getenv("MODEL_URI")
        self.tracking_uri = (
            tracking_uri if tracking_uri is not None else os.getenv("MLFLOW_TRACKING_URI")
        )
        self.model_name = model_name or os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
        self.model_alias = model_alias or os.getenv("MODEL_ALIAS", DEFAULT_MODEL_ALIAS)
        self.model_path = model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)

        self.model: Any = None
        self.model_source: str = "heuristic"
        self.model_version: str | None = None
        self.run_id: str | None = None
        self._load_model()

    def reload(self) -> None:
        """Re-reads environment settings and reloads the model."""
        self.model_uri = os.getenv("MODEL_URI")
        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        self.model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
        self.model_alias = os.getenv("MODEL_ALIAS", DEFAULT_MODEL_ALIAS)
        self.model_path = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
        self._load_model()

    def _reset_metadata(self) -> None:
        self.model = None
        self.model_source = "heuristic"
        self.model_version = None
        self.run_id = None

    def _load_model(self) -> None:
        self._reset_metadata()

        # 1. Live MLflow Registry or explicit MODEL_URI
        target_uri = self.model_uri or (
            f"models:/{self.model_name}@{self.model_alias}" if self.tracking_uri else None
        )
        if target_uri and self._try_load_mlflow_uri(target_uri):
            return

        # 2. Local exported MLflow model directory (contains MLmodel file)
        local_path = Path(self.model_path)
        if (local_path / "MLmodel").is_file() and self._try_load_mlflow_dir(local_path):
            return

        # 3. Local joblib artifact fallback
        for candidate in (local_path, Path(LEGACY_JOBLIB_PATH)):
            if candidate.is_file() and self._try_load_joblib(candidate):
                return

        logger.warning(
            "No MLflow or local model artifact available "
            f"(uri={target_uri!r}, path={self.model_path!r}). "
            "Using domain-informed baseline heuristic."
        )

    def _try_load_mlflow_uri(self, uri: str) -> bool:
        try:
            import mlflow
            from mlflow import MlflowClient

            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)

            version: str | None = None
            run_id: str | None = None
            if uri.startswith("models:/"):
                spec = uri.removeprefix("models:/")
                client = MlflowClient()
                if "@" in spec:
                    name, alias = spec.split("@", 1)
                    mv = client.get_model_version_by_alias(name, alias)
                    version, run_id = str(mv.version), mv.run_id
                elif "/" in spec:
                    name, ver = spec.split("/", 1)
                    mv = client.get_model_version(name, ver)
                    version, run_id = str(mv.version), mv.run_id

            loaded = mlflow.pyfunc.load_model(uri)
            if run_id is None:
                run_id = getattr(getattr(loaded, "metadata", None), "run_id", None)

            self.model = loaded
            self.model_source = uri
            self.model_version = version
            self.run_id = run_id
            logger.info(
                f"Loaded MLflow model from {uri} (version={version!r}, run_id={run_id!r})"
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not load MLflow model from {uri!r}: {e}")
            return False

    def _try_load_mlflow_dir(self, path: Path) -> bool:
        try:
            import mlflow

            loaded = mlflow.pyfunc.load_model(str(path))
            version_file = path / ".model_version"
            version = (
                version_file.read_text().strip() or None if version_file.is_file() else None
            )
            run_id = getattr(getattr(loaded, "metadata", None), "run_id", None)

            self.model = loaded
            self.model_source = str(path)
            self.model_version = version
            self.run_id = run_id
            logger.info(
                f"Loaded local MLflow model artifact from {path} "
                f"(version={version!r}, run_id={run_id!r})"
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load local MLflow artifact from {path}: {e}")
            return False

    def _try_load_joblib(self, path: Path) -> bool:
        try:
            import joblib

            self.model = joblib.load(path)
            self.model_source = str(path)
            logger.info(f"Loaded joblib model artifact from {path}")
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load joblib model from {path}: {e}")
            return False

    def is_loaded(self) -> bool:
        """Returns True if a real serialized model artifact is loaded."""
        return self.model is not None

    def predict(self, instances: list[FlightInstance]) -> list[DelayCategory]:
        """Generates predictions for a batch of flight records, preserving input order."""
        return self.predict_with_source(instances)[0]

    def predict_with_source(
        self, instances: list[FlightInstance]
    ) -> tuple[list[DelayCategory], list[PredictionSource]]:
        """Like predict, and also says who answered each flight: the model or the fallback heuristic.

        The prediction log (D-013) records the source, so fallback answers are never counted
        as the model's performance. It is returned rather than stored on the predictor, which
        is shared by all requests: two requests at once would overwrite each other's value.

        The source is per flight: a flight with a missing feature goes to the heuristic, since
        the model's input schema has no room for missing values, and the rest of the batch still
        goes to the model. If the model fails, the whole batch falls back.
        """
        # Baseline heuristic fallback based on EDA insights (time-of-day delay accumulation)
        classes = [self._baseline_predict(inst) for inst in instances]
        sources: list[PredictionSource] = ["fallback"] * len(instances)

        complete = [i for i, inst in enumerate(instances) if self._has_all_features(inst)]
        if self.model is not None and complete:
            try:
                df = self._instances_to_dataframe([instances[i] for i in complete])
                raw_preds = list(self.model.predict(df))
                if len(raw_preds) != len(complete):
                    raise ValueError(f"{len(raw_preds)} predictions for {len(complete)} flights")
                for i, pred in zip(complete, raw_preds):
                    classes[i] = self._normalize_prediction(pred)
                    sources[i] = "model"
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Model prediction failed ({e}); falling back to baseline heuristic."
                )
        return classes, sources

    @staticmethod
    def _has_all_features(instance: FlightInstance) -> bool:
        """True if every model feature has a value (FL_DATE is not a feature: MONTH etc. come from it)."""
        return all(value is not None for value in instance.model_dump(exclude={"FL_DATE"}).values())

    @staticmethod
    def _instances_to_dataframe(instances: list[FlightInstance]) -> pd.DataFrame:
        """Builds a DataFrame of allowed pre-departure features typed to match MLflow signatures.

        The model's input schema is strict: whole numbers must be int64 and the rest float64
        (src/training/train.py, input_example). Only flights with every feature get here, so
        the int64 cast never meets a missing value.
        """
        df = pd.DataFrame([inst.model_dump(exclude={"FL_DATE"}) for inst in instances])
        for col in INT_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("int64")
        for col in FLOAT_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("float64")
        return df

    @staticmethod
    def _baseline_predict(instance: FlightInstance) -> DelayCategory:
        """Domain-informed baseline heuristic based on 2022-2023 EDA findings.

        Late-evening flights accumulate upstream delays across the National Airspace System.
        """
        if instance.CRS_DEP_TIME is None:
            return "on_time"

        dep_hour = instance.CRS_DEP_TIME // 100

        # High risk hours: 21:00-24:00 (late night departures have highest severe delay frequency)
        if dep_hour >= 21:
            if instance.DISTANCE is None:
                return "moderate_delay"
            return "severe_delay" if instance.DISTANCE > 1200 else "moderate_delay"
        # Moderate risk hours: 17:00-20:59
        elif dep_hour >= 17:
            return "moderate_delay"
        # Morning & early afternoon flights are overwhelmingly on time (~85%+)
        else:
            return "on_time"

    @staticmethod
    def _normalize_prediction(pred: Any) -> DelayCategory:
        """Normalizes model outputs (integers 0/1/2 or string labels) to valid DelayCategory."""
        if pred in ("on_time", "moderate_delay", "severe_delay"):
            return pred  # type: ignore[return-value]

        # Numeric mapping convention: 0 -> on_time, 1 -> moderate_delay, 2 -> severe_delay
        mapping = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}
        if pred in mapping:
            return mapping[pred]

        logger.warning(f"Unrecognized prediction value {pred!r}, defaulting to 'on_time'")
        return "on_time"


# Global singleton instance
predictor = FlightDelayPredictor()
