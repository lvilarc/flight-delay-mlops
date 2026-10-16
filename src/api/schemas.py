from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DelayCategory = Literal["on_time", "moderate_delay", "severe_delay"]


def parse_flight_date(val: str | date) -> date:
    """Parses BTS dates in multiple formats (e.g. '2025-05-15', '1/1/2022 12:00:00 AM', '1/1/2022')."""
    if isinstance(val, date):
        return val

    if not isinstance(val, str):
        raise TypeError(f"Expected date string, got {type(val).__name__}")

    s = val.strip()
    for fmt in (
        "%Y-%m-%d",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%y",
    ):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass

    try:
        return datetime.fromisoformat(s).date()
    except ValueError:
        pass

    raise ValueError(f"Invalid date format: {val!r}. Expected YYYY-MM-DD or M/D/YYYY.")


class FlightInstance(BaseModel):
    """Raw flight record with attributes known before scheduled departure.

    Conforms to configs/allowed_columns.yaml and the BTS schema specification.
    Unknown extra attributes (e.g. non-feature pre-departure metadata) are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    # Date / Time
    FL_DATE: str = Field(
        ...,
        description="Flight date in YYYY-MM-DD or M/D/YYYY format",
        examples=["2025-05-15"],
    )
    CRS_DEP_TIME: int = Field(
        ...,
        description="Scheduled departure time in hhmm local format (e.g. 930 for 09:30)",
        examples=[930],
    )
    CRS_ARR_TIME: int = Field(
        ...,
        description="Scheduled arrival time in hhmm local format (midnight is 2400 or 0)",
        examples=[1205],
    )
    CRS_ELAPSED_TIME: float = Field(
        ...,
        description="Scheduled flight duration in minutes",
        examples=[155.0],
    )
    DISTANCE: float = Field(
        ...,
        description="Flight distance in miles",
        examples=[950.0],
    )

    # Identifiers & Categoricals
    OP_UNIQUE_CARRIER: str = Field(
        ...,
        description="Operating carrier 2-letter airline code (e.g. AA, DL, UA)",
        examples=["AA"],
    )
    ORIGIN: str = Field(
        ...,
        description="Origin airport 3-letter IATA code (e.g. DFW, ORD)",
        examples=["DFW"],
    )
    DEST: str = Field(
        ...,
        description="Destination airport 3-letter IATA code (e.g. ORD, LAX)",
        examples=["ORD"],
    )
    ORIGIN_STATE_ABR: str | None = Field(
        default=None,
        description="Origin 2-letter state abbreviation",
        examples=["TX"],
    )
    DEST_STATE_ABR: str | None = Field(
        default=None,
        description="Destination 2-letter state abbreviation",
        examples=["IL"],
    )

    # Calendar features (optional in request; derived from FL_DATE if omitted)
    MONTH: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Month (1-12)",
    )
    DAY_OF_WEEK: int | None = Field(
        default=None,
        ge=1,
        le=7,
        description="Day of week (1=Monday, ..., 7=Sunday, matching BTS convention)",
    )
    DAY_OF_MONTH: int | None = Field(
        default=None,
        ge=1,
        le=31,
        description="Day of month (1-31)",
    )

    @field_validator("FL_DATE")
    @classmethod
    def validate_and_normalize_date(cls, v: str) -> str:
        parsed = parse_flight_date(v)
        return parsed.isoformat()

    @model_validator(mode="after")
    def populate_calendar_features(self) -> "FlightInstance":
        """Derives or aligns MONTH, DAY_OF_MONTH, and DAY_OF_WEEK with FL_DATE.

        If calendar features are omitted from the payload, they are automatically computed from
        FL_DATE using the BTS convention (1=Monday ... 7=Sunday). If contradictory values are
        passed, FL_DATE is the single source of truth and enforces consistency.
        """
        parsed = parse_flight_date(self.FL_DATE)
        if self.MONTH is None or self.MONTH != parsed.month:
            self.MONTH = parsed.month
        if self.DAY_OF_MONTH is None or self.DAY_OF_MONTH != parsed.day:
            self.DAY_OF_MONTH = parsed.day
        if self.DAY_OF_WEEK is None or self.DAY_OF_WEEK != parsed.isoweekday():
            self.DAY_OF_WEEK = parsed.isoweekday()
        return self


class PredictRequest(BaseModel):
    """Batch prediction request containing an array of flight records."""

    instances: list[FlightInstance] = Field(
        ...,
        min_length=1,
        description="Array of raw flight records",
        examples=[
            [
                {
                    "FL_DATE": "2025-05-15",
                    "CRS_DEP_TIME": 930,
                    "CRS_ARR_TIME": 1205,
                    "CRS_ELAPSED_TIME": 155.0,
                    "DISTANCE": 950.0,
                    "OP_UNIQUE_CARRIER": "AA",
                    "ORIGIN": "DFW",
                    "DEST": "ORD",
                    "ORIGIN_STATE_ABR": "TX",
                    "DEST_STATE_ABR": "IL",
                },
                {
                    "FL_DATE": "2025-05-16",
                    "CRS_DEP_TIME": 1945,
                    "CRS_ARR_TIME": 2210,
                    "CRS_ELAPSED_TIME": 145.0,
                    "DISTANCE": 733.0,
                    "OP_UNIQUE_CARRIER": "DL",
                    "ORIGIN": "ATL",
                    "DEST": "LGA",
                    "ORIGIN_STATE_ABR": "GA",
                    "DEST_STATE_ABR": "NY",
                },
            ]
        ],
    )


class PredictResponse(BaseModel):
    """Batch prediction response containing predicted delay categories preserving order."""

    classifications: list[DelayCategory] = Field(
        ...,
        description="Predicted delay severity categories preserving the input order",
        examples=[["on_time", "moderate_delay"]],
    )
