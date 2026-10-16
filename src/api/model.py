import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.api.schemas import DelayCategory, FlightInstance

logger = logging.getLogger(__name__)

# Valid delay categories defined in the assignment
CLASSES: list[DelayCategory] = ["on_time", "moderate_delay", "severe_delay"]


class FlightDelayPredictor:
    """Model loader and predictor for flight arrival delay severity.

    Supports loading scikit-learn / joblib pipelines or MLflow pyfunc models.
    Falls back to a domain-informed baseline heuristic if no model artifact is mounted,
    enabling full API development and CI testing before model training is complete.
    """

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or os.getenv("MODEL_PATH", "artifacts/model.joblib")
        self.model: Any = None
        self._load_model()

    def _load_model(self) -> None:
        path = Path(self.model_path)
        if not path.exists():
            logger.warning(
                f"No model artifact found at {self.model_path}. "
                "Using domain-informed baseline heuristic."
            )
            self.model = None
            return

        try:
            import joblib

            self.model = joblib.load(path)
            logger.info(f"Loaded model artifact from {self.model_path}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load model from {self.model_path}: {e}")
            self.model = None

    def is_loaded(self) -> bool:
        """Returns True if a real serialized model artifact is loaded."""
        return self.model is not None

    def predict(self, instances: list[FlightInstance]) -> list[DelayCategory]:
        """Generates predictions for a batch of flight records, preserving input order."""
        if not instances:
            return []

        # If a trained model is loaded, predict with it
        if self.model is not None:
            try:
                df = pd.DataFrame([inst.model_dump() for inst in instances])
                raw_preds = self.model.predict(df)
                return [self._normalize_prediction(p) for p in raw_preds]
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Model prediction failed ({e}); falling back to baseline heuristic."
                )

        # Baseline heuristic fallback based on EDA insights (time-of-day delay accumulation)
        return [self._baseline_predict(inst) for inst in instances]

    @staticmethod
    def _baseline_predict(instance: FlightInstance) -> DelayCategory:
        """Domain-informed baseline heuristic based on 2022-2023 EDA findings.

        Late-evening flights accumulate upstream delays across the National Airspace System.
        """
        dep_hour = instance.CRS_DEP_TIME // 100

        # High risk hours: 21:00-24:00 (late night departures have highest severe delay frequency)
        if dep_hour >= 21:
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
