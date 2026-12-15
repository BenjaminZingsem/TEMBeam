"""Composable stopping conditions with independent space and time semantics."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field

from .base import StrictModel
from .units import Time, si_value


class ExitDomain(StrictModel):
    type: Literal["exit_domain"] = "exit_domain"


class TimeLimit(StrictModel):
    type: Literal["time_limit"] = "time_limit"
    limit: Time

    def __init__(self, limit=None, **data):
        if limit is not None:
            data["limit"] = limit
        super().__init__(**data)
        if si_value(self.limit, "second") < 0.0:
            raise ValueError("time limit cannot be negative")


class AnyOf(StrictModel):
    type: Literal["any_of"] = "any_of"
    conditions: list["StopCondition"] = Field(min_length=1)

    def __init__(self, *conditions, **data):
        if conditions:
            data["conditions"] = list(conditions)
        super().__init__(**data)


class AllOf(StrictModel):
    type: Literal["all_of"] = "all_of"
    conditions: list["StopCondition"] = Field(min_length=1)

    def __init__(self, *conditions, **data):
        if conditions:
            data["conditions"] = list(conditions)
        super().__init__(**data)


StopCondition = Annotated[
    Union[ExitDomain, TimeLimit, AnyOf, AllOf],
    Field(discriminator="type"),
]
AnyOf.model_rebuild()
AllOf.model_rebuild()


def contains_exit_domain(condition: StopCondition) -> bool:
    if isinstance(condition, ExitDomain):
        return True
    if isinstance(condition, (AnyOf, AllOf)):
        return any(contains_exit_domain(child) for child in condition.conditions)
    return False


def contains_unexecutable_exit_conjunction(condition: StopCondition) -> bool:
    """Return whether current particle-removal semantics cannot honor the tree.

    A domain exit removes/terminates the particle immediately, so the current
    runtime cannot wait for another child of an ``all_of`` after that exit.
    Reject the ambiguous tree at validation instead of executing it like
    ``any_of``. A one-child conjunction remains a harmless serialized wrapper.
    """

    if isinstance(condition, AllOf) and len(condition.conditions) > 1 and contains_exit_domain(
        condition
    ):
        return True
    if isinstance(condition, (AnyOf, AllOf)):
        return any(contains_unexecutable_exit_conjunction(child) for child in condition.conditions)
    return False


def future_time_boundaries_s(condition: StopCondition, current_time_s: float) -> list[float]:
    if isinstance(condition, TimeLimit):
        limit = si_value(condition.limit, "second")
        return [limit] if limit > current_time_s else []
    if isinstance(condition, (AnyOf, AllOf)):
        return [
            boundary
            for child in condition.conditions
            for boundary in future_time_boundaries_s(child, current_time_s)
        ]
    return []


def evaluate_stop(condition: StopCondition, *, exited_domain: bool, time_s: float) -> tuple[bool, str | None]:
    if isinstance(condition, ExitDomain):
        return exited_domain, "exit_domain" if exited_domain else None
    if isinstance(condition, TimeLimit):
        stopped = time_s >= si_value(condition.limit, "second")
        return stopped, "time_limit" if stopped else None
    child_results = [
        evaluate_stop(child, exited_domain=exited_domain, time_s=time_s)
        for child in condition.conditions
    ]
    if isinstance(condition, AnyOf):
        for stopped, reason in child_results:
            if stopped:
                return True, reason
        return False, None
    stopped = all(result[0] for result in child_results)
    return stopped, "all_of" if stopped else None
