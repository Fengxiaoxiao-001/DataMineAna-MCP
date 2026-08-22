"""Built-in extension: OutlierReportMethod.

Detect outliers using the IQR method and return a per-column report.
Supports full report DataFrame, summary statistics, or flagged rows.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.common.base_method import BaseMethod, MethodResult, ParameterDef


class OutlierReportMethod(BaseMethod):
    """IQR-based outlier report.

    For each numeric column compute IQR and count rows falling outside
    [Q1 - k*IQR, Q3 + k*IQR].
    """

    @property
    def name(self) -> str:
        return "outlier_report"

    @property
    def description(self) -> str:
        return "Detect outliers per column using IQR and return counts and proportions"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(
                name="iqr_factor",
                type="float",
                required=False,
                default=1.5,
                description="IQR multiplier; larger values are more lenient",
            ),
            ParameterDef(
                name="columns",
                type="list",
                required=False,
                default=None,
                description="Column names to check; None auto-selects all numeric columns",
            ),
            ParameterDef(
                name="output",
                type="str",
                required=False,
                default="full",
                description="Output mode",
                options=["full", "summary", "flagged"],
            ),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        iqr_factor: float = kwargs.get("iqr_factor", 1.5)
        columns: List[str] | None = kwargs.get("columns", None)
        output: str = kwargs.get("output", "full")

        if columns is None:
            columns = df.select_dtypes(include="number").columns.tolist()

        if not columns:
            return MethodResult(
                df=df,
                success=True,
                message="No numeric columns to check",
                metrics={},
                details={},
            )

        rows: List[Dict[str, Any]] = []
        total_outliers = 0

        for col in columns:
            series = df[col].dropna()
            if len(series) == 0:
                rows.append({
                    "column": col,
                    "count": 0,
                    "total": 0,
                    "outlier_pct": 0.0,
                    "q1": None,
                    "q3": None,
                    "iqr": None,
                    "lower_bound": None,
                    "upper_bound": None,
                    "n_below": 0,
                    "n_above": 0,
                })
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr_val = q3 - q1
            lower = q1 - iqr_factor * iqr_val
            upper = q3 + iqr_factor * iqr_val

            n_below = int((series < lower).sum())
            n_above = int((series > upper).sum())
            n_outliers = n_below + n_above
            total_outliers += n_outliers

            rows.append({
                "column": col,
                "count": n_outliers,
                "total": int(len(series)),
                "outlier_pct": round(n_outliers / len(series) * 100, 2),
                "q1": round(q1, 6),
                "q3": round(q3, 6),
                "iqr": round(iqr_val, 6),
                "lower_bound": round(lower, 6),
                "upper_bound": round(upper, 6),
                "n_below": n_below,
                "n_above": n_above,
            })

        report_df = pd.DataFrame(rows)

        if output == "summary":
            display_df = report_df[["column", "count", "outlier_pct"]].copy()
        elif output == "flagged":
            display_df = df.copy()
            for col in columns:
                matched = report_df.loc[report_df["column"] == col]
                if matched.empty:
                    continue
                row = matched.iloc[0]
                lb, ub = row["lower_bound"], row["upper_bound"]
                if lb is not None:
                    display_df[col + "_outlier"] = (df[col] < lb) | (df[col] > ub)
        else:
            display_df = report_df

        metrics = {
            "total_outliers": total_outliers,
            "columns_checked": len(columns),
            "columns_with_outliers": int((report_df["count"] > 0).sum()),
        }
        details = {
            "iqr_factor": iqr_factor,
            "output_mode": output,
            "report": rows,
        }

        return MethodResult(
            df=display_df,
            success=True,
            message=f"Checked {len(columns)} columns, found {total_outliers} outliers total",
            metrics=metrics,
            details=details,
        )
