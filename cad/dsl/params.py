"""Declarative model inputs and deterministic verification samples."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from .context import current_context

_TYPES = {float: "number", int: "integer", bool: "boolean", str: "string"}


@dataclass(frozen=True)
class Param:
    default: float | int | bool | str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = "mm"
    description: str = ""
    choices: Sequence[str | int | float] | None = None

    def __post_init__(self):
        if type(self.default) not in _TYPES:
            raise ValueError("Unsupported parameter type")
        for value in (self.min, self.max, self.step):
            if value is not None and (
                type(self.default) not in (int, float)
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise ValueError("Bounds and steps require finite numeric values")
        if self.step is not None and self.step <= 0:
            raise ValueError("step must be positive")
        if self.choices is not None:
            if not self.choices or isinstance(self.choices, str):
                raise ValueError("choices must be a non-empty sequence of values")
            object.__setattr__(self, "choices", tuple(self.choices))
            for choice in self.choices:
                if type(choice) is not type(self.default):
                    raise ValueError("choices must have the same type as the default")
                self.validate("choice", choice)
        self.validate("default", self.default)

    def validate(self, name: str, value: Any):
        kind = type(self.default)
        if kind is float and type(value) is int:
            value = float(value)
        if type(value) is not kind or (kind is float and not math.isfinite(value)):
            raise ValueError(
                f"{name} must be a finite number"
                if kind is float
                else f"{name} must be {kind.__name__}"
            )
        if self.choices is not None and value not in self.choices:
            raise ValueError(f"{name} must be one of {list(self.choices)}, got {value!r}")
        if self.min is not None and value < self.min:
            raise ValueError(f"{name} must be >= {self.min}")
        if self.max is not None and value > self.max:
            raise ValueError(f"{name} must be <= {self.max}")
        return value

    def schema(self):
        result = {
            "type": _TYPES[type(self.default)],
            "default": self.default,
            "x-unit": self.unit,
            "description": self.description,
        }
        for key, value in (
            ("minimum", self.min),
            ("maximum", self.max),
            ("multipleOf", self.step),
        ):
            if value is not None:
                result[key] = value
        if self.choices is not None:
            result["enum"] = list(self.choices)
        return result


class Params:
    @classmethod
    def _fields(cls) -> dict[str, Param]:
        return {
            key: value
            for base in reversed(cls.__mro__)
            for key, value in vars(base).items()
            if isinstance(value, Param)
        }

    def __init__(self, **overrides: Any):
        fields = self._fields()
        unknown = overrides.keys() - fields.keys()
        if unknown:
            raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        for key, param in fields.items():
            setattr(self, key, param.validate(key, overrides.get(key, param.default)))

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, Any] | None = None) -> Self:
        params = cls(**(overrides or {}))
        # Direct DSL callers can omit the initial values when sampling this build.
        cls._build_inputs().setdefault(cls, params.to_dict())
        return params

    @staticmethod
    def _build_inputs() -> dict[type, dict[str, Any]]:
        try:
            ctx = current_context()
        except RuntimeError:
            return {}
        return vars(ctx).setdefault("_initial_params", {})

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self._fields()}

    @classmethod
    def to_json_schema(cls) -> dict[str, Any]:
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": False,
            "properties": {k: p.schema() for k, p in cls._fields().items()},
        }

    @classmethod
    def sweep_samples(
        cls, max_samples: int = 16, *, initial: Mapping[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        defaults = cls().to_dict()
        if initial is None:
            initial = cls._build_inputs().get(cls, defaults)
        bounds = {"min": {}, "max": {}}
        samples = [("default", defaults)] if initial != defaults else []
        singles = []
        for key, param in cls._fields().items():
            if param.choices is not None:
                for choice in dict.fromkeys(param.choices):
                    values = defaults | {key: choice}
                    if values != defaults and values != initial:
                        samples.append((f"{key}_{choice}", values))
                continue
            for side, rounding in (("min", math.ceil), ("max", math.floor)):
                value = getattr(param, side)
                if value is not None:
                    value = (
                        rounding(value) if type(param.default) is int else float(value)
                    )
                    bounds[side][key] = value
                    singles.append((f"{key}_{side}", defaults | {key: value}))
        extremes = [
            (f"all_{side}", defaults | values)
            for side, values in bounds.items()
            if values
        ]
        # Named configurations are mandatory. Keep the original ten-sample
        # numeric budget within the remaining space.
        limit = min(max_samples, len(samples) + 10)
        for label, values in extremes + singles:
            if len(samples) >= limit:
                break
            if values != initial and all(values != s for _, s in samples):
                samples.append((label, values))
        return samples
