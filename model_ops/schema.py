from typing import Annotated, Literal
from uuid import UUID

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Count = Annotated[int, Field(ge=0, le=2**63 - 1, strict=True)]
Binary = Annotated[int, Field(ge=0, le=1, strict=True)]
Category = Annotated[int, Field(ge=1, le=2, strict=True)]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_failures: Count
    subscription_months: Count
    seconds_of_use: Count
    call_frequency: Count
    sms_frequency: Count
    distinct_called_numbers: Count
    complaint: Binary
    tariff_plan: Category
    account_status: Category


class LabeledFeatures(Features):
    churn: Binary


class Prediction(BaseModel):
    prediction_id: UUID
    model_version: int
    churn_probability: float
    prediction: Literal[0, 1]


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: UUID
    churn: Binary


NUMERICAL = (
    "call_failures",
    "subscription_months",
    "seconds_of_use",
    "call_frequency",
    "sms_frequency",
    "distinct_called_numbers",
)
CATEGORICAL = ("complaint", "tariff_plan", "account_status")
FEATURE_NAMES = (*NUMERICAL, *CATEGORICAL)
DATASET_COLUMNS = {
    "Call Failure": "call_failures",
    "Subscription Length": "subscription_months",
    "Seconds of Use": "seconds_of_use",
    "Frequency of use": "call_frequency",
    "Frequency of SMS": "sms_frequency",
    "Distinct Called Numbers": "distinct_called_numbers",
    "Complains": "complaint",
    "Tariff Plan": "tariff_plan",
    "Status": "account_status",
    "Churn": "churn",
}


def feature_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows, columns=FEATURE_NAMES).astype("int64")


def validate_labeled(frame: pd.DataFrame) -> pd.DataFrame:
    records = TypeAdapter(list[LabeledFeatures]).validate_python(frame.to_dict("records"))
    return pd.DataFrame.from_records([record.model_dump() for record in records])
