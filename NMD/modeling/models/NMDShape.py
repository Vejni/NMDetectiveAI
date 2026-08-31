"""Interpretable additive regression for normalized NMD efficiency."""

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


class NMDShapeRegressor:
    """Fit non-overlapping penultimate-exon, start, and long-exon components."""

    _REQUIRED_COLUMNS = (
        "gencode_v26_distance_to_final_exon_exon_junction_nt",
        "gencode_v26_downstream_coding_junction_count",
        "gencode_v26_containing_transcript_exon_length_nt",
        "gencode_v26_distance_to_exon_5prime_end_nt",
        "gencode_v26_distance_to_exon_3prime_end_nt",
        "gencode_v26_coding_exon_number_from_5prime",
        "gencode_v26_coding_exon_number_from_3prime",
        "gencode_v26_distance_from_translation_start_nt",
        "gencode_v26_stop_type",
        "gencode_v26_distance_to_normal_stop_nt",
        "RNAHalfLife",
        "gencode_v26_transcript_exon_number_from_5prime",
        "gencode_v26_transcript_exon_number_from_3prime",
        "InLastExon",
    )
    _NUMERIC_CONTEXT_COLUMNS = (
        "gencode_v26_distance_to_normal_stop_nt",
        "RNAHalfLife",
        "gencode_v26_transcript_exon_count",
    )
    _DEFAULT_NUMERIC_CONTEXT_COLUMNS = (
        "gencode_v26_distance_to_normal_stop_nt",
        "RNAHalfLife",
    )

    def __init__(
        self,
        ridge_penalty: float = 1.0,
        long_exon_hinge_nt: Optional[int] = 2000,
        use_start_clusters: bool = False,
        use_gene_specific_ejc: bool = False,
        use_long_exon_pca: bool = False,
        use_gated_reinitiation: bool = False,
        start_midpoint_nt: float = 100.0,
        start_width_nt: float = 40.0,
        ejc_midpoint_nt: float = 55.0,
        ejc_width_nt: float = 3.0,
        use_last_exon: bool = False,
        numeric_context_columns: Optional[Tuple[str, ...]] = None,
        use_stop_type: bool = True,
        use_junction_count_weighting: bool = True,
        use_start_proximal: bool = True,
        use_long_exon: bool = True,
        use_ejc: bool = True,
        use_b_leaf_interactions: bool = False,
    ) -> None:
        """Initialize a staged NMD-shape model with fixed structural choices."""
        self.ridge_penalty = ridge_penalty
        self.long_exon_hinge_nt = long_exon_hinge_nt
        self.use_start_clusters = use_start_clusters
        self.use_gene_specific_ejc = use_gene_specific_ejc
        self.use_long_exon_pca = use_long_exon_pca
        self.use_gated_reinitiation = use_gated_reinitiation
        self.use_last_exon = use_last_exon
        self.numeric_context_columns = (
            self._DEFAULT_NUMERIC_CONTEXT_COLUMNS
            if numeric_context_columns is None
            else numeric_context_columns
        )
        self.use_stop_type = use_stop_type
        self.use_junction_count_weighting = use_junction_count_weighting
        self.use_start_proximal = use_start_proximal
        self.use_long_exon = use_long_exon
        self.use_ejc = use_ejc
        self.use_b_leaf_interactions = use_b_leaf_interactions
        self.ejc_parameters_: Dict[str, float] = {
            "amplitude": np.nan,
            "midpoint_nt": ejc_midpoint_nt,
            "width_nt": ejc_width_nt,
            "junction_saturation": 1.0,
        }
        self.start_parameters_: Dict[str, float] = {
            "midpoint_nt": start_midpoint_nt,
            "width_nt": start_width_nt,
        }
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
        required_columns = list(self._REQUIRED_COLUMNS)
        if self.use_start_clusters:
            required_columns.append("nmd_shape_start_cluster")
        if self.use_gene_specific_ejc:
            required_columns.extend(
                ["nmd_shape_pe_midpoint_nt", "nmd_shape_pe_width_nt"]
            )
        if self.use_long_exon_pca:
            required_columns.extend(
                [
                    "nmd_shape_long_exon_pc1",
                    "nmd_shape_long_exon_pc2",
                    "nmd_shape_long_exon_pc3",
                    "nmd_shape_long_exon_pca_available",
                ]
            )
        if self.use_gated_reinitiation:
            required_columns.extend(
                [
                    "gencode_v26_has_downstream_inframe_aug",
                    "gencode_v26_nearest_downstream_inframe_aug_distance_nt",
                    "gencode_v26_nearest_downstream_inframe_aug_kozak_matches",
                    "gencode_v26_downstream_inframe_orf_length_codons",
                ]
            )
        missing = [column for column in required_columns if column not in table]
        if missing:
            raise ValueError(f"NMD-shape input is missing required columns: {missing}")

    def _prepare_context(self, table: pd.DataFrame, fit: bool) -> np.ndarray:
        context_columns = []
        numeric_columns = list(self.numeric_context_columns)
        if self.use_long_exon_pca:
            numeric_columns.extend(
                [
                    "nmd_shape_long_exon_pc1",
                    "nmd_shape_long_exon_pc2",
                    "nmd_shape_long_exon_pc3",
                    "nmd_shape_long_exon_pca_available",
                ]
            )
        for column in numeric_columns:
            if column == "gencode_v26_transcript_exon_count":
                values = (
                    pd.to_numeric(
                        table["gencode_v26_transcript_exon_number_from_5prime"],
                        errors="coerce",
                    )
                    + pd.to_numeric(
                        table["gencode_v26_transcript_exon_number_from_3prime"],
                        errors="coerce",
                    )
                    - 1
                )
            else:
                values = pd.to_numeric(table[column], errors="coerce")
            if fit:
                self.context_medians_[column] = float(values.median())
                scale = float(values.std())
                self.context_scales_[column] = scale if scale > 0 else 1.0
            values = values.fillna(self.context_medians_[column])
            context_columns.append(
                ((values - self.context_medians_[column]) / self.context_scales_[column]).to_numpy()
            )

        if self.use_stop_type:
            stop_types = table["gencode_v26_stop_type"].fillna("unknown").astype(str)
            if fit:
                self.stop_types_ = sorted(stop_types.unique().tolist())
            for stop_type in self.stop_types_[1:]:
                context_columns.append(stop_types.eq(stop_type).astype(float).to_numpy())
        if not context_columns:
            return np.empty((len(table), 0))
        return np.column_stack(context_columns)

    def _context_names(self) -> List[str]:
        """Return context coefficient names in design-matrix order."""
        numeric_columns = list(self.numeric_context_columns)
        if self.use_long_exon_pca:
            numeric_columns.extend(
                [
                    "nmd_shape_long_exon_pc1",
                    "nmd_shape_long_exon_pc2",
                    "nmd_shape_long_exon_pc3",
                    "nmd_shape_long_exon_pca_available",
                ]
            )
        return [
            *[f"context_{column}" for column in numeric_columns],
            *[f"context_stop_type_{stop_type}" for stop_type in self.stop_types_[1:]],
        ]

    def _linear_design(
        self,
        table: pd.DataFrame,
        fit: bool,
    ) -> Tuple[np.ndarray, List[str]]:
        exon_length = pd.to_numeric(
            table["gencode_v26_containing_transcript_exon_length_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        exon_position = pd.to_numeric(
            table["gencode_v26_distance_to_exon_5prime_end_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(exon_length).all() or not np.isfinite(exon_position).all():
            raise ValueError("NMD-shape exon geometry contains missing or non-numeric values")
        relative_position = np.clip(exon_position / np.maximum(exon_length - 1.0, 1.0), 0.0, 1.0)
        distance_to_exon_3prime_end = pd.to_numeric(
            table["gencode_v26_distance_to_exon_3prime_end_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        coding_exon_from_5prime = pd.to_numeric(
            table["gencode_v26_coding_exon_number_from_5prime"], errors="coerce"
        ).to_numpy(dtype=float)
        coding_exon_from_3prime = pd.to_numeric(
            table["gencode_v26_coding_exon_number_from_3prime"], errors="coerce"
        ).to_numpy(dtype=float)
        internal_exon = ((coding_exon_from_5prime > 1) & (coding_exon_from_3prime > 2)).astype(float)
        long_exon_gate = internal_exon * self._sigmoid((exon_length - 400.0) / 75.0)
        log_excess_length = long_exon_gate * np.log1p(
            np.maximum(exon_length - 400.0, 0.0) / 400.0
        )
        attenuated_position = (
            long_exon_gate
            * relative_position
            / (1.0 + np.maximum(exon_length - 500.0, 0.0) / 1000.0)
        )
        terminal_length_gate = (
            np.ones(len(table))
            if self.long_exon_hinge_nt is None
            else self._sigmoid((exon_length - self.long_exon_hinge_nt) / 150.0)
        )
        terminal_500nt = (
            internal_exon
            * terminal_length_gate
            * self._sigmoid((500.0 - distance_to_exon_3prime_end) / 75.0)
        )

        last_exon = pd.to_numeric(table["InLastExon"], errors="coerce").to_numpy(dtype=float)
        distance_to_start = pd.to_numeric(
            table["gencode_v26_distance_from_translation_start_nt"], errors="coerce"
        ).to_numpy(dtype=float)
        start_escape = self._sigmoid(
            (self.start_parameters_["midpoint_nt"] - distance_to_start)
            / self.start_parameters_["width_nt"]
        )
        if self.use_start_clusters:
            start_cluster = pd.to_numeric(
                table["nmd_shape_start_cluster"], errors="coerce"
            ).to_numpy(dtype=float)
            start_columns = [
                start_escape * ~np.isfinite(start_cluster),
                *[
                    start_escape * (start_cluster == cluster)
                    for cluster in (1, 2, 3)
                ],
            ]
            start_names = [
                "start_proximal_unassigned",
                "start_proximal_cluster_1",
                "start_proximal_cluster_2",
                "start_proximal_cluster_3",
            ]
        else:
            start_columns = [start_escape]
            start_names = ["start_proximal_escape"]
        if not self.use_start_proximal:
            start_columns = []
            start_names = []

        if self.use_gated_reinitiation:
            has_aug = pd.to_numeric(
                table["gencode_v26_has_downstream_inframe_aug"], errors="coerce"
            ).fillna(0.0).to_numpy(dtype=float)
            aug_distance = pd.to_numeric(
                table["gencode_v26_nearest_downstream_inframe_aug_distance_nt"],
                errors="coerce",
            ).fillna(0.0).to_numpy(dtype=float)
            kozak_matches = pd.to_numeric(
                table["gencode_v26_nearest_downstream_inframe_aug_kozak_matches"],
                errors="coerce",
            ).fillna(0.0).to_numpy(dtype=float)
            orf_length = pd.to_numeric(
                table["gencode_v26_downstream_inframe_orf_length_codons"],
                errors="coerce",
            ).fillna(0.0).to_numpy(dtype=float)
            reinitiation_columns = [
                start_escape * has_aug,
                start_escape * has_aug * np.exp(-aug_distance / 150.0),
                start_escape * has_aug * np.clip(kozak_matches / 2.0, 0.0, 1.0),
                start_escape
                * has_aug
                * np.log1p(np.maximum(orf_length, 0.0))
                / np.log1p(1000.0),
            ]
            reinitiation_names = [
                "reinitiation_inframe_aug",
                "reinitiation_short_aug_distance",
                "reinitiation_kozak_strength",
                "reinitiation_orf_length",
            ]
        else:
            reinitiation_columns = []
            reinitiation_names = []

        structural_values = (
            exon_length,
            exon_position,
            distance_to_exon_3prime_end,
            coding_exon_from_5prime,
            coding_exon_from_3prime,
            last_exon,
            distance_to_start,
        )
        if not all(np.isfinite(values).all() for values in structural_values):
            raise ValueError("NMD-shape structural features contain missing or non-numeric values")
        context = self._prepare_context(table, fit=fit)
        regional_columns = [last_exon] if self.use_last_exon else []
        regional_names = ["regional_last_exon"] if self.use_last_exon else []
        if self.use_b_leaf_interactions:
            within_50nt = pd.to_numeric(
                table["50ntToLastEJ"], errors="coerce"
            ).to_numpy(dtype=float)
            b_last_exon = last_exon > 0
            b_start_proximal = (~b_last_exon) & (distance_to_start < 150)
            b_long_exon = (
                (~b_last_exon)
                & (~b_start_proximal)
                & (exon_length > 407)
            )
            b_near_junction = (
                (~b_last_exon)
                & (~b_start_proximal)
                & (~b_long_exon)
                & (within_50nt > 0)
            )
            b_leaf_columns = [
                b_last_exon.astype(float),
                b_start_proximal.astype(float),
                b_long_exon.astype(float),
                b_near_junction.astype(float),
            ]
            b_leaf_names = [
                "b_leaf_last_exon",
                "b_leaf_start_proximal",
                "b_leaf_long_exon",
                "b_leaf_near_junction",
            ]
        else:
            b_leaf_columns = []
            b_leaf_names = []
        long_exon_columns = (
            [long_exon_gate, log_excess_length, attenuated_position, terminal_500nt]
            if self.use_long_exon
            else []
        )
        long_exon_names = (
            [
                "long_exon_gate",
                "long_exon_log_excess_length",
                "long_exon_attenuated_position",
                "long_exon_terminal_500nt",
            ]
            if self.use_long_exon
            else []
        )
        names = [
            "intercept",
            *regional_names,
            *b_leaf_names,
            *start_names,
            *reinitiation_names,
            *long_exon_names,
            *self._context_names(),
        ]
        design = np.column_stack(
            [
                np.ones(len(table)),
                *regional_columns,
                *b_leaf_columns,
                *start_columns,
                *reinitiation_columns,
                *long_exon_columns,
                context,
            ]
        )
        return design, names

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
        if self.use_gene_specific_ejc:
            row_midpoint = pd.to_numeric(
                table["nmd_shape_pe_midpoint_nt"], errors="coerce"
            ).to_numpy(dtype=float)
            row_width = pd.to_numeric(
                table["nmd_shape_pe_width_nt"], errors="coerce"
            ).to_numpy(dtype=float)
            row_midpoint = np.where(np.isfinite(row_midpoint), row_midpoint, midpoint_nt)
            row_width = np.where(
                np.isfinite(row_width) & (row_width > 0), row_width, width_nt
            )
            transition = self._sigmoid((distance - row_midpoint) / row_width)
        else:
            transition = self._sigmoid((distance - midpoint_nt) / width_nt)
        if self.use_junction_count_weighting:
            junction_effect = 1.0 - np.exp(
                -junction_saturation * np.maximum(junction_count, 0.0)
            )
        else:
            junction_effect = (junction_count > 0).astype(float)
        return amplitude * transition * junction_effect

    def _ridge_coefficients(self, design: np.ndarray, target: np.ndarray) -> np.ndarray:
        penalty = np.eye(design.shape[1]) * self.ridge_penalty
        penalty[0, 0] = 0.0
        try:
            return np.linalg.solve(design.T @ design + penalty, design.T @ target)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(design.T @ design + penalty, design.T @ target, rcond=None)[0]

    def fit(self, table: pd.DataFrame, label_col: str = "NMDeff_Norm") -> "NMDShapeRegressor":
        """Fit ridge-penalized amplitudes for fixed biological basis functions."""
        self._validate(table)
        if label_col not in table:
            raise ValueError(f"NMD-shape input is missing target column: {label_col}")
        target = pd.to_numeric(table[label_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(target).all():
            raise ValueError(f"NMD-shape target {label_col} contains missing or non-numeric values")
        design, names = self._linear_design(table, fit=True)
        ejc_basis = self._ejc_component(
            table,
            (
                1.0,
                self.ejc_parameters_["midpoint_nt"],
                self.ejc_parameters_["width_nt"],
                self.ejc_parameters_["junction_saturation"],
            ),
        )
        fit_design = np.column_stack([design, ejc_basis]) if self.use_ejc else design
        coefficients = self._ridge_coefficients(fit_design, target)
        linear_coefficients = coefficients[:-1] if self.use_ejc else coefficients
        self.linear_coefficients_ = dict(zip(names, linear_coefficients))
        self.ejc_parameters_["amplitude"] = (
            float(coefficients[-1]) if self.use_ejc else 0.0
        )
        self.is_fitted_ = True
        return self

    def predict_components(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return fitted additive contributions and their total prediction."""
        if not self.is_fitted_:
            raise ValueError("Fit NMDShapeRegressor before predicting")
        self._validate(table)
        design, names = self._linear_design(table, fit=False)
        coefficients = np.array([self.linear_coefficients_[name] for name in names])
        ejc = self._ejc_component(
            table,
            (
                self.ejc_parameters_["amplitude"],
                self.ejc_parameters_["midpoint_nt"],
                self.ejc_parameters_["width_nt"],
                self.ejc_parameters_["junction_saturation"],
            ),
        )
        contribution = {
            name: design[:, index] * coefficients[index]
            for index, name in enumerate(names)
        }
        regional = contribution.get("regional_last_exon", np.zeros(len(table))) + sum(
            values
            for name, values in contribution.items()
            if name.startswith("b_leaf_")
        )
        start_proximal = sum(
            values
            for name, values in contribution.items()
            if name.startswith("start_proximal_")
        )
        long_exon = sum(
            values for name, values in contribution.items() if name.startswith("long_exon_")
        )
        context = sum(
            values
            for name, values in contribution.items()
            if name.startswith(("context_", "reinitiation_"))
        )
        intercept = np.repeat(coefficients[0], len(table))
        return pd.DataFrame(
            {
                "nmd_shape_intercept": intercept,
                "nmd_shape_ejc": ejc,
                "nmd_shape_regional": regional,
                "nmd_shape_start_proximal": start_proximal,
                "nmd_shape_long_exon": long_exon,
                "nmd_shape_context": context,
                "nmd_shape_prediction": (
                    intercept
                    + ejc
                    + regional
                    + start_proximal
                    + long_exon
                    + context
                ),
            },
            index=table.index,
        )

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Predict normalized NMD efficiency."""
        return self.predict_components(table)["nmd_shape_prediction"].to_numpy()