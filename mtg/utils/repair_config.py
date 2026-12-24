"""Typed finite-domain declarations and exact modification-cost parameters."""
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from .core import require
from .exact_values import runtime_value


def exact_parameter(value, name, *, positive=False):
    require(type(value) in {int, float}, "repair_parameter", f"{name} must be a finite number")
    number = Decimal(str(value))
    require(number.is_finite() and (number > 0 if positive else number >= 0),
            "repair_parameter", f"{name} must be {'positive' if positive else 'nonnegative'} and finite")
    return Fraction(number)


def typed_runtime(value, dtype, name):
    valid = {"integer": type(value) is int,
             "numerical": type(value) in {int, float},
             "categorical": isinstance(value, str),
             "boolean": type(value) is bool,
             "datetime": isinstance(value, str)}
    require(valid.get(dtype, False), "repair_domain_type", f"Invalid {dtype} value in {name}: {value!r}")
    try:
        return int(value) if dtype == "boolean" else runtime_value(value, dtype)
    except (ValueError, TypeError, OverflowError) as exc:
        require(False, "repair_domain_type", f"Invalid value in {name}: {exc}")


def default_domain_step(dtype, repair):
    """Read the configured candidate step and express it in exact runtime units."""
    if dtype == "integer":
        return runtime_value(1, dtype)
    key, scale = (("numeric_precision", runtime_value(1, "numerical"))
                  if dtype == "numerical" else ("datetime_precision", 1000000))
    value = repair[key]
    require(type(value) in {int, float, str}, "repair_precision", f"repair.{key} must be a number")
    try:
        step = Decimal(str(value)) * scale
    except InvalidOperation:
        require(False, "repair_precision", f"Invalid repair.{key}: {value!r}")
    require(step.is_finite() and step > 0 and step == step.to_integral_value(),
            "repair_precision", f"repair.{key} must be a positive multiple of {Decimal(1) / scale}")
    return int(step)


def _domain_shape(spec, name):
    require(isinstance(spec, Mapping), "repair_domain", f"{name} must be an object")
    if set(spec) == {"values"}:
        require(isinstance(spec["values"], (list, tuple)), "repair_domain", f"{name}.values must be a list")
    else:
        require(set(spec) == {"lower", "upper", "step"}, "repair_domain",
                f"{name} requires values OR lower/upper/step")


def normalize_domain_spec(spec, dtype, name):
    _domain_shape(spec, name)
    if "values" in spec:
        return {"values": tuple(sorted({typed_runtime(v, dtype, name) for v in spec["values"]}))}
    require(set(spec) == {"lower", "upper", "step"} and dtype in {"integer", "numerical", "datetime"},
            "repair_domain", f"{name} requires values OR lower/upper/step for a numeric/time column")
    lower, upper = (typed_runtime(spec[key], dtype, name) for key in ("lower", "upper"))
    if dtype == "datetime":
        require(type(spec["step"]) is int, "repair_domain", f"{name}.step must be integer microseconds")
        step = spec["step"]
    else:
        step = typed_runtime(spec["step"], dtype, name + ".step")
    require(step > 0 and lower <= upper, "repair_domain", f"{name} needs positive step and lower <= upper")
    return {"lower": lower, "upper": upper, "step": step}


def validate_repair_configuration(repair, metadata):
    require(isinstance(repair, Mapping), "repair_config", "repair must be an object")
    require(not ({"lambda_zero", "lambda_distance"} & set(repair)), "repair_config",
            "Use alpha/beta; obsolete lambda_zero/lambda_distance are unsupported")
    for dtype in ("numerical", "datetime"):
        default_domain_step(dtype, repair)
    for key in ("alpha", "beta"):
        exact_parameter(repair[key], "repair." + key)
    if "gamma" in repair:
        exact_parameter(repair["gamma"], "repair.gamma")
    if "density_bins" in repair:
        require(type(repair["density_bins"]) is int and repair["density_bins"] >= 1,
                "repair_parameter", "repair.density_bins must be a positive integer")
    if "density_smoothing" in repair:
        exact_parameter(repair["density_smoothing"], "repair.density_smoothing", positive=True)
    if "density_precision" in repair:
        require(type(repair["density_precision"]) is int and repair["density_precision"] >= 1,
                "repair_parameter", "repair.density_precision must be a positive integer")
    if "interior_candidates" in repair:
        require(type(repair["interior_candidates"]) is int and repair["interior_candidates"] >= 0,
                "repair_parameter", "repair.interior_candidates must be a nonnegative integer")
    if "max_prefix_states" in repair:
        require(type(repair["max_prefix_states"]) is int and repair["max_prefix_states"] >= 0,
                "repair_parameter", "repair.max_prefix_states must be a nonnegative integer")
    if "enable_prefix_sum" in repair:
        require(type(repair["enable_prefix_sum"]) is bool,
                "repair_parameter", "repair.enable_prefix_sum must be a boolean")
    if "dp_postprocess" in repair:
        require(type(repair["dp_postprocess"]) is bool,
                "repair_parameter", "repair.dp_postprocess must be a boolean")
    if "write_stage_artifacts" in repair:
        require(type(repair["write_stage_artifacts"]) is bool,
                "repair_parameter", "repair.write_stage_artifacts must be a boolean")
    if "write_verification_artifacts" in repair:
        require(type(repair["write_verification_artifacts"]) is bool,
                "repair_parameter", "repair.write_verification_artifacts must be a boolean")
    if "solver" in repair:
        require(repair["solver"] in {"auto", "milp", "cpsat", "z3"},
                "repair_parameter", "repair.solver must be one of auto, milp, cpsat, z3")
    columns = {f"{table}.{column}": spec for table, table_spec in metadata["tables"].items()
               for column, spec in (table_spec.get("columns") or {}).items()}
    for key in ("domains", "base_weights", "field_scales"):
        mapping = repair[key]
        require(isinstance(mapping, Mapping) and set(mapping) <= set(columns), "repair_config",
                f"repair.{key} must map existing table.column names")
        for name, value in mapping.items():
            if key == "domains":
                if "sdtype" in columns[name]:
                    normalize_domain_spec(value, columns[name]["sdtype"], "repair.domains." + name)
                else:
                    _domain_shape(value, "repair.domains." + name)
            else:
                exact_parameter(value, "repair." + key + "." + name, positive=True)
    for name, spec in columns.items():
        if "domain" in spec:
            if "sdtype" in spec:
                normalize_domain_spec(spec["domain"], spec["sdtype"], "metadata." + name + ".domain")
            else:
                _domain_shape(spec["domain"], "metadata." + name + ".domain")
