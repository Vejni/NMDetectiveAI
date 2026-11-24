"""Hierarchical, shape-aware decision tree for normalized NMD efficiency."""

import json
from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def transcript_geometry(
    exon_lengths: Sequence[int],
    utr5_length: int,
    cds_length: int,
    positions: Sequence[int],
) -> pd.DataFrame:
    """NMDetective-B+ features for PTCs in one transcript.

    Uses the definitions the model was fitted with
    (``NMD.analysis.annotate_ptc_genomic_features``).

    Args:
        exon_lengths: Exon lengths in transcript (5'->3') order.
        utr5_length: Length of the 5' UTR in the spliced mRNA.
        cds_length: CDS length including the stop codon.
        positions: 0-based mRNA positions of the first base of each PTC codon.
    """
    positions = np.asarray(positions, dtype=int)
    lengths = np.asarray(exon_lengths, dtype=int)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    exon_index = np.searchsorted(ends, positions, side="right")
    coding = np.flatnonzero((starts < utr5_length + cds_length) & (ends > utr5_length))
    last_coding_exon = int(coding[-1])
    # Final coding junction (CDS coordinate) minus the 1-based PTC CDS position.
    final_junction = max(int(starts[last_coding_exon]), utr5_length)
    return pd.DataFrame(
        {
            "InLastExon": exon_index == len(lengths) - 1,
            "gencode_v26_distance_from_translation_start_nt": positions - utr5_length,
            "gencode_v26_containing_transcript_exon_length_nt": lengths[exon_index],
            "gencode_v26_distance_to_exon_5prime_end_nt": positions - starts[exon_index],
            "gencode_v26_distance_to_final_exon_exon_junction_nt": (
                final_junction - positions - 1
            ),
            "gencode_v26_downstream_coding_junction_count": np.maximum(
                last_coding_exon - exon_index, 0
            ),
        }
    )


class NMDetectiveBPlus:
    """Fit smooth within-leaf predictors in an NMDetective-B hierarchy."""

    _REQUIRED_COLUMNS = (
        "InLastExon",
        "gencode_v26_distance_from_translation_start_nt",
        "gencode_v26_containing_transcript_exon_length_nt",
        "gencode_v26_distance_to_exon_5prime_end_nt",
        "gencode_v26_distance_to_final_exon_exon_junction_nt",
        "gencode_v26_downstream_coding_junction_count",
    )

    def __init__(
        self,
        start_threshold_nt: float = 250.0,
        long_exon_threshold_nt: float = 407.0,
        ejc_threshold_nt: float = 100.0,
        ridge_penalty: float = 1.0,
        use_last_exon: bool = True,
        use_start: bool = True,
        use_long_exon: bool = True,
        use_ejc: bool = True,
        smooth_start: bool = True,
        smooth_long_exon: bool = True,
        smooth_ejc: bool = True,
    ) -> None:
        """Initialize the fixed tree structure and routing thresholds."""
        self.start_threshold_nt = start_threshold_nt
        self.long_exon_threshold_nt = long_exon_threshold_nt
        self.ejc_threshold_nt = ejc_threshold_nt
        self.ridge_penalty = ridge_penalty
        self.use_last_exon = use_last_exon
        self.use_start = use_start
        self.use_long_exon = use_long_exon
        self.use_ejc = use_ejc
        self.smooth_start = smooth_start
        self.smooth_long_exon = smooth_long_exon
        self.smooth_ejc = smooth_ejc
        self.leaf_means_: Dict[str, float] = {}
        self.start_parameters_: Dict[str, float] = {}
        self.ejc_parameters_: Dict[str, float] = {}
        self.long_exon_coefficients_: Dict[str, float] = {}
        self.training_leaf_counts_: Dict[str, int] = {}
        self.is_fitted_ = False

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        """Evaluate a numerically stable logistic sigmoid."""
        return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))

    def _validate(self, table: pd.DataFrame) -> None:
        """Validate columns required for routing and within-leaf prediction."""
        missing = [column for column in self._REQUIRED_COLUMNS if column not in table]
        if missing:
            raise ValueError(f"NMDetective-B+ input is missing columns: {missing}")

    def _route(self, table: pd.DataFrame) -> pd.Series:
        """Assign each observation to exactly one hierarchical leaf."""
        last_exon = pd.to_numeric(table["InLastExon"], errors="coerce").eq(1)
        distance_to_start = pd.to_numeric(
            table["gencode_v26_distance_from_translation_start_nt"],
            errors="coerce",
        )
        exon_length = pd.to_numeric(
            table["gencode_v26_containing_transcript_exon_length_nt"],
            errors="coerce",
        )
        distance_to_junction = pd.to_numeric(
            table["gencode_v26_distance_to_final_exon_exon_junction_nt"],
            errors="coerce",
        )
        downstream_junctions = pd.to_numeric(
            table["gencode_v26_downstream_coding_junction_count"],
            errors="coerce",
        )
        if pd.concat(
            [distance_to_start, exon_length, distance_to_junction, downstream_junctions],
            axis=1,
        ).isna().any().any():
            raise ValueError("NMDetective-B+ routing features contain missing values")

        leaf = pd.Series("baseline_mean", index=table.index, dtype="object")
        if self.use_last_exon:
            leaf.loc[last_exon] = "last_exon_mean"
        remaining = ~last_exon if self.use_last_exon else pd.Series(True, index=table.index)
        start = remaining & self.use_start & distance_to_start.le(self.start_threshold_nt)
        leaf.loc[start] = "start_sigmoid"
        remaining &= ~start
        long_exon = remaining & self.use_long_exon & exon_length.gt(
            self.long_exon_threshold_nt
        )
        leaf.loc[long_exon] = "long_exon_surface"
        remaining &= ~long_exon
        ejc = (
            remaining
            & self.use_ejc
            & downstream_junctions.gt(0)
            & distance_to_junction.le(self.ejc_threshold_nt)
        )
        leaf.loc[ejc] = "ejc_sigmoid"
        return leaf

    def _fit_profile_curve(
        self,
        values: np.ndarray,
        target: np.ndarray,
        midpoint_bounds: Tuple[float, float],
        width_bounds: Tuple[float, float],
        decreasing: bool,
    ) -> Dict[str, float]:
        """Fit midpoint and width while profiling the intercept and amplitude."""
        midpoint_initial = float(np.median(values))
        width_initial = max(float(np.std(values)) / 2.0, width_bounds[0])

        def design(parameters: np.ndarray) -> np.ndarray:
            midpoint = parameters[0]
            width = np.exp(parameters[1])
            argument = midpoint - values if decreasing else values - midpoint
            return np.column_stack(
                [np.ones(len(values)), self._sigmoid(argument / width)]
            )

        def objective(parameters: np.ndarray) -> float:
            curve_design = design(parameters)
            coefficients = np.linalg.lstsq(curve_design, target, rcond=None)[0]
            residuals = target - curve_design @ coefficients
            return float(residuals @ residuals)

        result = minimize(
            objective,
            np.array([midpoint_initial, np.log(width_initial)]),
            method="L-BFGS-B",
            bounds=[
                midpoint_bounds,
                (np.log(width_bounds[0]), np.log(width_bounds[1])),
            ],
            options={"maxiter": 200, "ftol": 1e-12},
        )
        curve_design = design(result.x)
        coefficients = np.linalg.lstsq(curve_design, target, rcond=None)[0]
        return {
            "intercept": float(coefficients[0]),
            "amplitude": float(coefficients[1]),
            "midpoint_nt": float(result.x[0]),
            "width_nt": float(np.exp(result.x[1])),
            "optimizer_success": bool(result.success),
        }

    def _long_exon_design(self, table: pd.DataFrame) -> np.ndarray:
        """Build the no-hinge length-by-position surface for the long-exon leaf."""
        exon_length = pd.to_numeric(
            table["gencode_v26_containing_transcript_exon_length_nt"],
            errors="coerce",
        ).to_numpy(dtype=float)
        distance_to_5prime = pd.to_numeric(
            table["gencode_v26_distance_to_exon_5prime_end_nt"],
            errors="coerce",
        ).to_numpy(dtype=float)
        relative_position = np.clip(
            distance_to_5prime / np.maximum(exon_length - 1.0, 1.0),
            0.0,
            1.0,
        )
        log_excess_length = np.log1p(
            np.maximum(exon_length - self.long_exon_threshold_nt, 0.0)
            / self.long_exon_threshold_nt
        )
        attenuated_position = relative_position / (
            1.0 + np.maximum(exon_length - 500.0, 0.0) / 1000.0
        )
        return np.column_stack(
            [
                np.ones(len(table)),
                log_excess_length,
                attenuated_position,
            ]
        )

    def fit(
        self,
        table: pd.DataFrame,
        label_col: str = "NMDeff_Norm",
    ) -> "NMDetectiveBPlus":
        """Fit leaf means, sigmoid geometry, and the long-exon surface."""
        self._validate(table)
        target = pd.to_numeric(table[label_col], errors="coerce")
        if target.isna().any():
            raise ValueError(f"NMDetective-B+ target {label_col} contains missing values")
        leaves = self._route(table)
        self.training_leaf_counts_ = leaves.value_counts().to_dict()

        for leaf_name in leaves.unique():
            self.leaf_means_[leaf_name] = float(
                target.loc[leaves.eq(leaf_name)].mean()
            )

        start_mask = leaves.eq("start_sigmoid")
        if self.smooth_start and start_mask.any():
            self.start_parameters_ = self._fit_profile_curve(
            pd.to_numeric(
                table.loc[start_mask, "gencode_v26_distance_from_translation_start_nt"]
            ).to_numpy(dtype=float),
            target.loc[start_mask].to_numpy(dtype=float),
            midpoint_bounds=(0.0, self.start_threshold_nt),
            width_bounds=(2.0, 150.0),
            decreasing=True,
        )

        long_mask = leaves.eq("long_exon_surface")
        if self.smooth_long_exon and long_mask.any():
            long_design = self._long_exon_design(table.loc[long_mask])
            penalty = np.eye(long_design.shape[1]) * self.ridge_penalty
            penalty[0, 0] = 0.0
            coefficients = np.linalg.solve(
                long_design.T @ long_design + penalty,
                long_design.T @ target.loc[long_mask].to_numpy(dtype=float),
            )
            self.long_exon_coefficients_ = dict(
                zip(
                    ("intercept", "log_excess_length", "attenuated_position"),
                    coefficients,
                )
            )

        ejc_mask = leaves.eq("ejc_sigmoid")
        if self.smooth_ejc and ejc_mask.any():
            self.ejc_parameters_ = self._fit_profile_curve(
            pd.to_numeric(
                table.loc[
                    ejc_mask,
                    "gencode_v26_distance_to_final_exon_exon_junction_nt",
                ]
            ).to_numpy(dtype=float),
            target.loc[ejc_mask].to_numpy(dtype=float),
            midpoint_bounds=(0.0, self.ejc_threshold_nt),
            width_bounds=(0.5, 50.0),
            decreasing=False,
        )
        self.is_fitted_ = True
        return self

    def predict_components(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return prediction and hierarchical leaf assignment for each observation."""
        if not self.is_fitted_:
            raise ValueError("Fit NMDetectiveBPlus before predicting")
        self._validate(table)
        leaves = self._route(table)
        prediction = np.full(len(table), np.nan)

        for leaf_name in leaves.unique():
            mask = leaves.eq(leaf_name).to_numpy()
            prediction[mask] = self.leaf_means_[leaf_name]

        start_mask = leaves.eq("start_sigmoid").to_numpy()
        if self.smooth_start and start_mask.any():
            start_distance = pd.to_numeric(
                table.loc[start_mask, "gencode_v26_distance_from_translation_start_nt"]
            ).to_numpy(dtype=float)
            prediction[start_mask] = self.start_parameters_[
                "intercept"
            ] + self.start_parameters_["amplitude"] * self._sigmoid(
                (self.start_parameters_["midpoint_nt"] - start_distance)
                / self.start_parameters_["width_nt"]
            )

        long_mask = leaves.eq("long_exon_surface").to_numpy()
        if self.smooth_long_exon and long_mask.any():
            long_coefficients = np.array(list(self.long_exon_coefficients_.values()))
            prediction[long_mask] = (
                self._long_exon_design(table.loc[long_mask]) @ long_coefficients
            )

        ejc_mask = leaves.eq("ejc_sigmoid").to_numpy()
        if self.smooth_ejc and ejc_mask.any():
            ejc_distance = pd.to_numeric(
                table.loc[
                    ejc_mask,
                    "gencode_v26_distance_to_final_exon_exon_junction_nt",
                ]
            ).to_numpy(dtype=float)
            prediction[ejc_mask] = self.ejc_parameters_[
                "intercept"
            ] + self.ejc_parameters_["amplitude"] * self._sigmoid(
                (ejc_distance - self.ejc_parameters_["midpoint_nt"])
                / self.ejc_parameters_["width_nt"]
            )
        if not np.isfinite(prediction).all():
            raise ValueError("NMDetective-B+ produced non-finite predictions")
        return pd.DataFrame(
            {
                "nmdetective_b_plus_leaf": leaves.to_numpy(),
                "nmdetective_b_plus_prediction": prediction,
            },
            index=table.index,
        )

    def to_parameters(self) -> Dict:
        """Return the fitted model as a JSON-serialisable parameter dictionary."""
        if not self.is_fitted_:
            raise ValueError("Fit NMDetectiveBPlus before exporting parameters")
        return {
            "routing_thresholds": {
                "start_threshold_nt": self.start_threshold_nt,
                "long_exon_threshold_nt": self.long_exon_threshold_nt,
                "ejc_threshold_nt": self.ejc_threshold_nt,
            },
            "training_leaf_counts": self.training_leaf_counts_,
            "leaf_means": self.leaf_means_,
            "start_sigmoid": self.start_parameters_,
            "long_exon_surface": self.long_exon_coefficients_,
            "ejc_sigmoid": self.ejc_parameters_,
            "ridge_penalty": self.ridge_penalty,
        }

    @classmethod
    def from_parameters(cls, parameters: Dict) -> "NMDetectiveBPlus":
        """Restore a fitted model from ``to_parameters`` output."""
        thresholds = parameters["routing_thresholds"]
        model = cls(
            start_threshold_nt=thresholds["start_threshold_nt"],
            long_exon_threshold_nt=thresholds["long_exon_threshold_nt"],
            ejc_threshold_nt=thresholds["ejc_threshold_nt"],
            ridge_penalty=parameters["ridge_penalty"],
        )
        model.training_leaf_counts_ = parameters["training_leaf_counts"]
        model.leaf_means_ = parameters["leaf_means"]
        model.start_parameters_ = parameters["start_sigmoid"]
        model.long_exon_coefficients_ = {
            name: parameters["long_exon_surface"][name]
            for name in ("intercept", "log_excess_length", "attenuated_position")
        }
        model.ejc_parameters_ = parameters["ejc_sigmoid"]
        model.is_fitted_ = True
        return model

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NMDetectiveBPlus":
        """Load a fitted model from a JSON parameter file."""
        with open(path) as handle:
            return cls.from_parameters(json.load(handle))

    def save(self, path: Union[str, Path]) -> None:
        """Write the fitted parameters to a JSON file."""
        with open(path, "w") as handle:
            json.dump(self.to_parameters(), handle, indent=2)

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Predict normalized NMD efficiency."""
        return self.predict_components(table)["nmdetective_b_plus_prediction"].to_numpy()