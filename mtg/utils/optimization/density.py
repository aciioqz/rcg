"""Empirical column density estimation for nonlinear distribution-preserving penalties and interior candidates."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from ..exact_values import NUMERIC_SCALE, runtime_value


@dataclass(frozen=True)
class ColumnDensity:
    table: str
    column: str
    dtype: str
    total: int
    smoothing: float
    precision: int
    # For categorical/boolean: counts map {runtime_val: count}
    counts: object = None
    # For numeric/datetime: sorted bin edges (len = n_bins + 1) and bin counts (len = n_bins)
    bin_edges: tuple = ()
    bin_counts: tuple = ()
    sorted_values: tuple = ()

    def probability(self, value) -> float:
        if self.total <= 0 or value is None:
            return 1.0
        eps = self.smoothing
        if self.dtype in {"categorical", "boolean"}:
            k = max(len(self.counts), 1)
            cnt = self.counts.get(value, 0)
            return (cnt + eps) / (self.total + eps * (k + 1))
        n_bins = len(self.bin_counts)
        if n_bins == 0:
            return 1.0
        lo, hi = self.bin_edges[0], self.bin_edges[-1]
        if hi <= lo:
            cnt = self.total if value == lo else 0
            return (cnt + eps) / (self.total + eps * 2)
        if value < lo or value > hi:
            # Out-of-observed-support tail probability.
            return eps / (self.total + eps * (n_bins + 2))
        ratio = (value - lo) / (hi - lo)
        idx = min(n_bins - 1, max(0, int(ratio * n_bins)))
        return (self.bin_counts[idx] + eps) / (self.total + eps * (n_bins + 2))

    def penalty(self, value) -> Fraction:
        """Quantized rational -log(p_hat(v)) >= 0 with fixed denominator to prevent Fraction blowup."""
        p = max(1e-12, min(1.0, self.probability(value)))
        raw = max(0.0, -math.log(p))
        return Fraction(round(raw * self.precision), self.precision)

    def interior_candidates(self, k: int, *, step=None) -> tuple:
        """Return up to k empirical high-density interior values (quantiles for numeric, top-k for categorical)."""
        if k <= 0 or self.total <= 0:
            return ()
        if self.dtype in {"categorical", "boolean"}:
            ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
            return tuple(val for val, _ in ranked[:k])
        if not self.sorted_values:
            return ()
        n = len(self.sorted_values)
        picks = []
        seen = set()
        for i in range(1, k + 1):
            q = i / (k + 1)
            val = self.sorted_values[min(n - 1, max(0, int(q * (n - 1))))]
            if self.dtype == "integer":
                val = (val // NUMERIC_SCALE) * NUMERIC_SCALE
            elif step and step > 0:
                val = round(val / step) * step
            if val not in seen:
                seen.add(val)
                picks.append(val)
        return tuple(picks)


def build_column_densities(context, column_names) -> dict:
    """Build per-column empirical densities.

    In DP post-processing mode (or when start_db is empty), estimates strictly from D0
    to preserve differential privacy post-processing immunity.
    """
    repair = context.config["repair"]
    bins = int(repair.get("density_bins", 32))
    smoothing = float(repair.get("density_smoothing", 1.0))
    precision = int(repair.get("density_precision", 10000))
    dp_mode = bool(repair.get("dp_postprocess", False))
    use_d0 = dp_mode or not any(len(rows) > 0 for rows in context.start_db.values())
    source_db = context.D0 if use_d0 else context.start_db

    profiles = {}
    for name in sorted(set(column_names)):
        table, column = name.split(".")
        dtype = context.metadata["tables"][table]["columns"][column]["sdtype"]
        rows = source_db.get(table, ())
        vals = []
        for row in rows:
            rv = runtime_value(row[column], dtype)
            if rv is not None:
                vals.append(rv)
        total = len(vals)
        if dtype in {"categorical", "boolean"}:
            profiles[name] = ColumnDensity(
                table=table, column=column, dtype=dtype, total=total,
                smoothing=smoothing, precision=precision,
                counts=dict(Counter(vals)),
            )
        else:
            sorted_vals = tuple(sorted(vals))
            if not sorted_vals:
                profiles[name] = ColumnDensity(
                    table=table, column=column, dtype=dtype, total=0,
                    smoothing=smoothing, precision=precision,
                )
            else:
                lo, hi = sorted_vals[0], sorted_vals[-1]
                n_bins = max(1, min(bins, len(set(sorted_vals))))
                if hi <= lo:
                    edges = (lo, hi)
                    bcounts = (total,)
                else:
                    edges = tuple(lo + (hi - lo) * i / n_bins for i in range(n_bins + 1))
                    counts = [0] * n_bins
                    span = hi - lo
                    for v in sorted_vals:
                        idx = min(n_bins - 1, max(0, int(((v - lo) / span) * n_bins)))
                        counts[idx] += 1
                    bcounts = tuple(counts)
                profiles[name] = ColumnDensity(
                    table=table, column=column, dtype=dtype, total=total,
                    smoothing=smoothing, precision=precision,
                    bin_edges=edges, bin_counts=bcounts, sorted_values=sorted_vals,
                )
    return profiles
