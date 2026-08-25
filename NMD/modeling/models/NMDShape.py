"""Constrained interpretable regression model for normalized NMD efficiency."""

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class NMDShapeRegressor:
    """Fit the EJC, regional, long-exon, and small-context NMD-shape model.

    The fitted EJC contribution is a positive logistic transition in distance to
    the final junction, saturated by the number of downstream coding junctions.
    The regional module includes an explicit last-exon baseline, a monotone
    start-distance transition, a smooth exon-length transition, and a local
    final-junction effect. The long-exon contribution follows the prespecified
    log-length, relative-position, and distal-region hinge terms. The
    start-proximal reinitiation index is deliberately excluded until its
    complete prespecified sequence features are available from annotation.
    """

    _REQUIRED_COLUMNS = (
        "gencode_v26_distance_to_final_exon_exon_junction_nt",
        "gencode_v26_downstream_coding_junction_count",
        "gencode_v26_containing_transcript_exon_length_nt",
        "gencode_v26_distance_to_exon_5prime_end_nt",
        "gencode_v26_stop_type",
        "PTC_EJC_dist",
        "gencode_v26_distance_to_normal_stop_nt",
        "RNAHalfLife",
        "gencode_v26_transcript_exon_number_from_5prime",
        "gencode_v26_transcript_exon_number_from_3prime",
        "InLastExon",
        "DistanceToStart",
        "ExonLength",
        "50ntToLastEJ",
    )
    _NUMERIC_CONTEXT_COLUMNS = (
        "PTC_EJC_dist",
        "gencode_v26_distance_to_normal_stop_nt",
        "RNAHalfLife",
        "gencode_v26_transcript_exon_number_from_5prime",
        "gencode_v26_transcript_exon_number_from_3prime",
    )

    def __init__(
        self,
        ridge_penalty: float = 1.0,
        long_exon_hinge_nt: int = 2000,
    ) -> None:
        """Initialize a staged NMD-shape model with fixed structural choices."""
        self.ridge_penalty = ridge_penalty
        self.long_exon_hinge_nt = long_exon_hinge_nt
        self.ejc_parameters_: Dict[str, float] = {}
        self.linear_coefficients_: Dict[str, float] = {}
        self.context_medians_: Dict[str, float] = {}
        self.context_scales_: Dict[str, float] = {}
        self.stop_types_: List[str] = []
        self.is_fitted_ = False

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _validate(self, table: pd.DataFrame) -> None:
        missing = [column for column in self._REQUIRED_COLUMNS if column not in table]
        if missing:
            raise ValueError(f"NMD-shape input is missing required columns: {missing}")

    def _prepare_context(self, table: pd.DataFrame, fit: bool) -> np.ndarray:
        context_columns = []
        for column in self._NUMERIC_CONTEXT_COLUMNS:
            values = pd.to_numeric(table[column], errors="coerce")
            if column.endswith("number_from_3prime"):
                values = (
                    pd.to_numeric(
                        table["gencode_v26_transcript_exon_number_from_5prime"],
                        errors="coerce",
                    )
                    + values
                    - 1
                )
            if fit:
                self.context_medians_[column] = float(values.median())
                scale = float(values.std())
                self.context_scales_[column] = scale if scale > 0 else 1.0
            values = values.fillna(self.context_medians_[column])
            context_columns.append(
                ((values - self.context_medians_[column]) / self.context_scales_[column]).to_numpy()
            )

        stop_types = table["gencode_v26_stop_type"].fillna("unknown").astype(str)
        if fit:
            self.stop_types_ = sorted(stop_types.unique().tolist())
        for stop_type in self.stop_types_[1:]:
            context_columns.append(stop_types.eq(stop_type).astype(float).to_numpy())
        return np.column_stack(context_columns)

    def _linear_design(self, table: pd.DataFrame, fit: bool) -> np.ndarray:
        exon_length = pd.to_numeric(
            table["gencode_v26_containing_transcript_exon_length_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        exon_position = pd.to_numeric(
            table["gencode_v26_distance_to_exon_5prime_end_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(exon_length).all() or not np.isfinite(exon_position).all():
            raise ValueError("NMD-shape exon geometry contains missing or non-numeric values")
        log_length = np.log(np.maximum(exon_length, 1.0))
        relative_position = np.clip(exon_position / np.maximum(exon_length - 1.0, 1.0), 0.0, 1.0)
        distal_hinge = np.maximum(0.0, relative_position - 0.5) * (
            exon_length > self.long_exon_hinge_nt
        )
        last_exon = pd.to_numeric(table["InLastExon"], errors="coerce").to_numpy(dtype=float)
        distance_to_start = pd.to_numeric(
            table["DistanceToStart"], errors="coerce"
        ).to_numpy(dtype=float)
        model_exon_length = pd.to_numeric(table["ExonLength"], errors="coerce").to_numpy(
            dtype=float
        )
        near_final_junction = pd.to_numeric(
            table["50ntToLastEJ"], errors="coerce"
        ).to_numpy(dtype=float)
        regional_values = (last_exon, distance_to_start, model_exon_length, near_final_junction)
        if not all(np.isfinite(values).all() for values in regional_values):
            raise ValueError("NMD-shape regional features contain missing or non-numeric values")
        start_distance_transition = self._sigmoid((distance_to_start - 150.0) / 25.0)
        exon_length_transition = self._sigmoid((model_exon_length - 407.0) / 75.0)
        context = self._prepare_context(table, fit=fit)
        return np.column_stack(
            [
                np.ones(len(table)),
                last_exon,
                start_distance_transition,
                exon_length_transition,
                near_final_junction,
                log_length,
                log_length * relative_position,
                distal_hinge,
                context,
            ]
        )

    def _ejc_component(self, table: pd.DataFrame, parameters: Iterable[float]) -> np.ndarray:
        amplitude, midpoint_nt, width_nt, junction_saturation = parameters
        distance = pd.to_numeric(
            table["gencode_v26_distance_to_final_exon_exon_junction_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        junction_count = pd.to_numeric(
            table["gencode_v26_downstream_coding_junction_count"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(distance).all() or not np.isfinite(junction_count).all():
            raise ValueError("NMD-shape EJC features contain missing or non-numeric values")
        transition = self._sigmoid((distance - midpoint_nt) / width_nt)
        junction_effect = 1.0 - np.exp(-junction_saturation * np.maximum(junction_count, 0.0))
        return amplitude * transition * junction_effect

    def _ridge_coefficients(self, design: np.ndarray, target: np.ndarray) -> np.ndarray:
        penalty = np.eye(design.shape[1]) * self.ridge_penalty
        penalty[0, 0] = 0.0
        try:
            return np.linalg.solve(design.T @ design + penalty, design.T @ target)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(design.T @ design + penalty, design.T @ target, rcond=None)[0]

    def fit(self, table: pd.DataFrame, label_col: str = "NMDeff_Norm") -> "NMDShapeRegressor":
        """Fit nonlinear EJC parameters and penalized additive coefficients."""
        self._validate(table)
        if label_col not in table:
            raise ValueError(f"NMD-shape input is missing target column: {label_col}")
        target = pd.to_numeric(table[label_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(target).all():
            raise ValueError(f"NMD-shape target {label_col} contains missing or non-numeric values")
        design = self._linear_design(table, fit=True)

        def objective(parameters: np.ndarray) -> float:
            residual_target = target - self._ejc_component(table, parameters)
            coefficients = self._ridge_coefficients(design, residual_target)
            residuals = residual_target - design @ coefficients
            return float(np.mean(residuals ** 2) + self.ridge_penalty * np.sum(coefficients[1:] ** 2))

        result = minimize(
            objective,
            x0=np.array([0.5, 50.0, 15.0, 1.0]),
            method="L-BFGS-B",
            bounds=((0.0, 5.0), (0.0, 150.0), (1.0, 100.0), (0.05, 5.0)),
        )
        if not result.success:
            raise RuntimeError(f"NMD-shape EJC optimization failed: {result.message}")
        self.ejc_parameters_ = dict(
            zip(("amplitude", "midpoint_nt", "width_nt", "junction_saturation"), result.x)
        )
        coefficients = self._ridge_coefficients(design, target - self._ejc_component(table, result.x))
        names = [
            "intercept",
            "regional_last_exon",
            "regional_start_distance_transition",
            "regional_exon_length_transition",
            "regional_near_final_junction",
            "long_exon_log_length",
            "long_exon_log_length_x_relative_position",
            "long_exon_distal_hinge",
            *[f"context_{column}" for column in self._NUMERIC_CONTEXT_COLUMNS],
            *[f"context_stop_type_{stop_type}" for stop_type in self.stop_types_[1:]],
        ]
        self.linear_coefficients_ = dict(zip(names, coefficients))
        self.is_fitted_ = True
        return self

    def predict_components(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return fitted additive contributions and their total prediction."""
        if not self.is_fitted_:
            raise ValueError("Fit NMDShapeRegressor before predicting")
        self._validate(table)
        design = self._linear_design(table, fit=False)
        coefficients = np.fromiter(self.linear_coefficients_.values(), dtype=float)
        ejc = self._ejc_component(table, list(self.ejc_parameters_.values()))
        regional = design[:, 1:5] @ coefficients[1:5]
        long_exon = design[:, 5:8] @ coefficients[5:8]
        context = design[:, 8:] @ coefficients[8:]
        intercept = np.repeat(coefficients[0], len(table))
        return pd.DataFrame(
            {
                "nmd_shape_intercept": intercept,
                "nmd_shape_ejc": ejc,
                "nmd_shape_regional": regional,
                "nmd_shape_long_exon": long_exon,
                "nmd_shape_context": context,
                "nmd_shape_prediction": intercept + ejc + regional + long_exon + context,
            },
            index=table.index,
        )

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Predict normalized NMD efficiency."""
        return self.predict_components(table)["nmd_shape_prediction"].to_numpy()