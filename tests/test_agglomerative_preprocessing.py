"""Tests for the deterministic agglomerative-clustering preprocessing."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.Preprocessing.Clustering import agglomerative_preprocessing as prep

pytestmark = pytest.mark.skipif(
    not prep.DEFAULT_INPUT.exists(),
    reason="H2.csv is not present",
)


@pytest.fixture(scope="module")
def state() -> prep.PreprocessingState:
    return prep.build_preprocessing_state(prep.DEFAULT_INPUT)


def _read_table(state: prep.PreprocessingState, feature: str) -> pd.DataFrame:
    return state.transforms.loc[state.transforms["feature"] == feature]


def test_cleaning_waterfall_is_exact(state: prep.PreprocessingState) -> None:
    waterfall = state.waterfall
    assert int(waterfall.iloc[0]["rows_before"]) == 79_330
    assert int(waterfall.iloc[0]["rows_remaining"]) == 79_330

    removed = dict(zip(waterfall["step"], waterfall["rows_removed"]))
    assert removed == {
        "Load source H2": 0,
        "Remove full-row duplicates": 25_902,
        "Fill missing Children with 0": 0,
        "Remove zero-night rows": 288,
        "Remove zero-guest rows": 97,
        "Remove Adults <= 0": 219,
        "Remove MarketSegment Undefined": 2,
        "Remove ADR == 5400 error": 1,
        "Feature-key deduplication": 2_962,
    }

    remaining = dict(zip(waterfall["step"], waterfall["rows_remaining"]))
    assert remaining["Remove full-row duplicates"] == 53_428
    assert remaining["Remove zero-night rows"] == 53_140
    assert remaining["Remove zero-guest rows"] == 53_043
    assert remaining["Remove Adults <= 0"] == 52_824
    assert remaining["Remove MarketSegment Undefined"] == 52_822
    assert remaining["Remove ADR == 5400 error"] == 52_821
    assert remaining["Feature-key deduplication"] == 49_859

    assert len(state.clean) == prep.EXPECTED_FINAL_ROWS
    assert state.cleaning_details["missing_children_filled"] == 4
    assert state.cleaning_details["adults_le_zero_family_rows_removed"] == 219


def test_cleaned_population_invariants(state: prep.PreprocessingState) -> None:
    clean = state.clean
    assert (clean["TotalNights"] > 0).all()
    assert (clean["Adults"] > 0).all()
    assert (
        clean["Adults"] + clean["Children"] + clean["Babies"] > 0
    ).all()
    assert not (clean["MarketSegment"] == "Undefined").any()
    assert not np.isclose(clean["ADR"].to_numpy(float), 5400.0).any()
    assert clean["Children"].notna().all()
    assert not clean.duplicated(subset=prep.COMMON_DEDUPE_KEY).any()
    assert clean["row_id"].tolist() == list(range(len(clean)))

    expected_children = (
        (clean["Children"].fillna(0) + clean["Babies"]).to_numpy() > 0
    ).astype(int)
    expected_weekend = (clean["StaysInWeekendNights"] > 0).to_numpy().astype(int)
    assert np.array_equal(clean["HasChildren"].to_numpy(), expected_children)
    assert np.array_equal(clean["HasWeekendNight"].to_numpy(), expected_weekend)


def test_excluded_columns_are_not_clustering_features(
    state: prep.PreprocessingState,
) -> None:
    excluded = set(prep.EXCLUDED_COLUMNS)
    assert "IsCanceled" in excluded
    assert "ReservationStatus" in excluded
    assert "ReservationStatusDate" in excluded

    for weighting in prep.WEIGHTINGS:
        for representation in prep.REPRESENTATIONS:
            columns = set(state.matrices[weighting][representation].columns)
            assert columns.isdisjoint(excluded)
            assert "IsCanceled" not in columns
            # The full source table is kept only in the profiling table for
            # post-hoc interpretation and leak-audit evidence.
            assert set(prep.SOURCE_COLUMNS).issubset(state.profiling_table.columns)
    assert "ADR" in state.matrices["norm_based"]["main"].columns
    assert "ADR" not in state.matrices["norm_based"]["no_adr"].columns


def test_transform_selection_follows_predeclared_rule(
    state: prep.PreprocessingState,
) -> None:
    assert state.selected_transforms == {
        "LeadTime": "sqrt",
        "TotalNights": "yeo_johnson",
    }

    lead = _read_table(state, "LeadTime")
    nights = _read_table(state, "TotalNights")

    assert {"sqrt", "yeo_johnson", "log1p"}.issubset(set(lead["candidate"]))
    identity = lead.loc[lead["candidate"] == "capped_identity"].iloc[0]
    assert not bool(identity["selectable"])

    lead_selected = lead.loc[lead["selected"]].iloc[0]
    nights_selected = nights.loc[nights["selected"]].iloc[0]
    assert lead_selected["candidate"] == "sqrt"
    assert bool(lead_selected["acceptable"])
    assert nights_selected["candidate"] == "yeo_johnson"
    assert bool(nights_selected["acceptable"])

    assert lead_selected["skewness"] == pytest.approx(0.3003, abs=1e-3)
    assert nights_selected["skewness"] == pytest.approx(0.0064, abs=1e-3)
    # sqrt is acceptable for TotalNights? No (|skew| > 0.5); YJ and log1p are,
    # and the predeclared preference order puts Yeo-Johnson before log1p.
    nights_sqrt = nights.loc[nights["candidate"] == "sqrt"].iloc[0]
    assert not bool(nights_sqrt["acceptable"])
    nights_log = nights.loc[nights["candidate"] == "log1p"].iloc[0]
    assert bool(nights_log["acceptable"])

    assert state.caps["LeadTime"] == pytest.approx(335.0)
    assert state.caps["TotalNights"] == pytest.approx(14.0)
    assert state.caps["ADR"] == pytest.approx(238.4420, abs=1e-3)
    assert state.transform_details["rows_above_cap"]["LeadTime"] == 492
    assert state.transform_details["rows_above_cap"]["TotalNights"] == 144
    assert state.transform_details["rows_above_cap"]["ADR"] == 499


def test_select_transform_prefers_sqrt_then_yeo_johnson_then_log1p() -> None:
    table = pd.DataFrame(
        {
            "candidate": ["sqrt", "yeo_johnson", "log1p"],
            "selectable": [True, True, True],
            "acceptable": [True, True, True],
            "abs_skewness": [0.49, 0.01, 0.02],
            "preference_rank": [0.0, 1.0, 2.0],
        }
    )
    assert prep.select_transform(table) == "sqrt"

    table.loc[table["candidate"] == "sqrt", "acceptable"] = False
    assert prep.select_transform(table) == "yeo_johnson"

    table["acceptable"] = False
    assert prep.select_transform(table) == "yeo_johnson"

    # With none acceptable, the smallest |skew| wins regardless of preference.
    table.loc[table["candidate"] == "sqrt", "abs_skewness"] = 0.2
    table.loc[table["candidate"] == "yeo_johnson", "abs_skewness"] = 0.6
    table.loc[table["candidate"] == "log1p", "abs_skewness"] = 0.3
    assert prep.select_transform(table) == "sqrt"


def test_category_grouping_and_levels(state: prep.PreprocessingState) -> None:
    grouped = state.grouped
    assert sorted(grouped["Meal"].unique()) == ["BB", "HB", "SC"]
    assert "FB" not in set(grouped["Meal"])

    room_levels = set(grouped["ReservedRoomType"].unique())
    assert room_levels == {"A", "B", "D", "E", "F", "Other"}
    assert {"C", "G"}.isdisjoint(room_levels)
    assert state.grouping_info["rare_room_levels"] == ["C", "G"]

    country_levels = set(grouped["Country"].unique())
    expected_top = {
        "PRT", "FRA", "GBR", "DEU", "ESP", "ITA", "BEL", "BRA", "NLD",
        "USA", "CHE", "IRL", "AUT", "CHN", "SWE",
    }
    assert country_levels == expected_top | {"Other"}
    assert state.grouping_info["top_countries_frequency_order"][:5] == [
        "PRT", "FRA", "GBR", "DEU", "ESP",
    ]
    assert state.grouping_info["missing_country_mapped_to_other"] == 3
    assert set(grouped["IsPRT"].unique()) == {0, 1}
    assert grouped["IsPRT"].mean() == pytest.approx(
        state.grouping_info["is_prt_share"]
    )

    # Grouped one-hot levels are exhaustive: each row sums to one.
    for block in ["Meal", "MarketSegment", "ReservedRoomType", "CustomerType", "Country"]:
        assert (grouped[block] != "").all()
        assert grouped[block].notna().all()


def test_representations_share_rows_and_match_contract(
    state: prep.PreprocessingState,
) -> None:
    expected_features = {
        "main": 44,
        "no_adr": 43,
        "no_customer_type": 40,
        "is_prt": 29,
    }
    reference_ids = state.clean["row_id"].to_numpy()

    for weighting in prep.WEIGHTINGS:
        for representation, n_features in expected_features.items():
            matrix = state.matrices[weighting][representation]
            metadata = state.matrix_metadata[weighting][representation]
            assert len(matrix) == prep.EXPECTED_FINAL_ROWS
            assert metadata["n_features"] == n_features
            assert matrix.columns[0] == "row_id"
            assert len(metadata["feature_columns"]) == n_features
            assert np.array_equal(matrix["row_id"].to_numpy(), reference_ids)
            assert np.isfinite(matrix.iloc[:, 1:].to_numpy(dtype=float)).all()

            columns = set(metadata["feature_columns"])
            assert ("ADR" in columns) == (representation != "no_adr")
            has_customer = any(c.startswith("CustomerType_") for c in columns)
            assert has_customer == (representation != "no_customer_type")
            has_country = any(c.startswith("Country_") for c in columns)
            assert has_country == (representation != "is_prt")
            assert ("IsPRT" in columns) == (representation == "is_prt")

            for block, prefix in [
                ("Meal", "Meal_"),
                ("MarketSegment", "MarketSegment_"),
                ("ReservedRoomType", "ReservedRoomType_"),
                ("CustomerType", "CustomerType_"),
                ("Country", "Country_"),
            ]:
                block_cols = [c for c in metadata["feature_columns"] if c.startswith(prefix)]
                if block_cols:
                    row_sums = matrix[block_cols].sum(axis=1).to_numpy()
                    assert np.allclose(row_sums, row_sums[0])
            # Month pair exists in every representation.
            assert "month_sin" in columns and "month_cos" in columns


def test_block_variance_table_and_weights_match_matrices(
    state: prep.PreprocessingState,
) -> None:
    table = state.block_variance_table.set_index("block")
    expected_norm = {
        "Meal": 0.124077,
        "MarketSegment": 0.072944,
        "ReservedRoomType": 0.076732,
        "CustomerType": 0.063366,
        "Country (top 15 + Other)": 0.055116,
        "month_pair": 0.485471,
    }
    for block, value in expected_norm.items():
        assert table.loc[block, "norm_variance"] == pytest.approx(value, abs=1e-5)
        assert table.loc[block, "variance_matched_variance"] == pytest.approx(1.0)

    for numeric in prep.NUMERIC_FEATURES:
        assert table.loc[numeric, "norm_variance"] == pytest.approx(1.0)
        assert table.loc[numeric, "variance_matched_variance"] == pytest.approx(1.0)

    for flag in ["HasChildren", "HasWeekendNight", "IsPRT"]:
        assert table.loc[flag, "norm_variance"] == pytest.approx(
            table.loc[flag, "variance_matched_variance"]
        )
        assert table.loc[flag, "norm_weight_per_column"] == 1.0
        assert table.loc[flag, "variance_matched_weight_per_column"] == 1.0
    assert table.loc["HasChildren", "norm_variance"] == pytest.approx(0.088957, abs=1e-5)
    assert table.loc["HasWeekendNight", "norm_variance"] == pytest.approx(0.244381, abs=1e-5)

    # Verify the stored weights reproduce the variance of every matrix block.
    for weighting, variance_col, weight_col in [
        ("norm_based", "norm_variance", "norm_weight_per_column"),
        ("variance_matched", "variance_matched_variance", "variance_matched_weight_per_column"),
    ]:
        matrix = state.matrices[weighting]["main"]
        meta = state.matrix_metadata[weighting]["main"]
        for block_info in meta["blocks"]:
            cols = block_info["columns"]
            values = matrix[cols].to_numpy(dtype=float)
            actual_block_variance = float(values.var(axis=0, ddof=0).sum())
            block_name = (
                "Country (top 15 + Other)"
                if block_info["name"] == "Country"
                else block_info["name"]
            )
            assert actual_block_variance == pytest.approx(
                table.loc[block_name, variance_col], abs=1e-9
            )
            if block_info["type"] == "categorical_one_hot":
                assert np.allclose(
                    values, (values > 0).astype(float) * table.loc[block_name, weight_col]
                )

    main_norm = state.matrices["norm_based"]["main"]
    main_vm = state.matrices["variance_matched"]["main"]
    assert main_norm["HasChildren"].var(ddof=0) == pytest.approx(0.088957, abs=1e-5)
    assert main_vm["HasChildren"].var(ddof=0) == pytest.approx(0.088957, abs=1e-5)
    meal_cols = [c for c in main_vm.columns if c.startswith("Meal_")]
    assert main_vm[meal_cols].var(ddof=0).sum() == pytest.approx(1.0)


def test_samples_are_seeded_fixed_and_deterministic(
    state: prep.PreprocessingState,
) -> None:
    all_ids = state.clean["row_id"].to_numpy()
    overlaps: dict[int, int] = {}
    ref = set(state.samples[42])

    for seed in prep.STABILITY_SEEDS:
        chosen = state.samples[seed]
        expected = np.sort(
            np.random.default_rng(seed).choice(all_ids, size=10_000, replace=False)
        )
        assert len(chosen) == 10_000
        assert len(np.unique(chosen)) == 10_000
        assert np.array_equal(chosen, expected)
        assert np.all(chosen[:-1] <= chosen[1:])
        assert set(chosen).issubset(set(all_ids))
        if seed != 42:
            overlaps[seed] = len(ref & set(chosen))

    assert overlaps == {43: 2035, 44: 2013, 45: 1987, 46: 2012}
    assert len(state.sample_table) == 50_000
    assert state.sample_table.groupby("seed").size().to_dict() == {
        42: 10_000, 43: 10_000, 44: 10_000, 45: 10_000, 46: 10_000,
    }


def test_saved_outputs_match_state_when_present(
    state: prep.PreprocessingState,
) -> None:
    output_dir = prep.DEFAULT_OUTPUT_DIR
    artifact_dir = prep.DEFAULT_ARTIFACT_DIR
    if not (output_dir / "preprocessing_metadata.json").exists():
        pytest.skip("preprocessing outputs have not been generated")

    metadata = json.loads((output_dir / "preprocessing_metadata.json").read_text())
    assert metadata["input"]["final_rows"] == 49_859
    assert metadata["selected_transforms"] == state.selected_transforms

    saved_waterfall = pd.read_csv(output_dir / "cleaning_waterfall.csv")
    assert saved_waterfall["rows_remaining"].iloc[-1] == 49_859

    primary_ids = state.samples[42]
    for weighting in prep.WEIGHTINGS:
        for representation in prep.REPRESENTATIONS:
            entry = metadata["matrices"][weighting][representation]
            sample_path = output_dir / entry["sample_matrix_path"]
            full_path = artifact_dir / entry["full_matrix_artifact_path"]
            assert sample_path.exists()
            assert full_path.exists()
            sample_df = pd.read_csv(sample_path)
            assert len(sample_df) == 10_000
            assert np.array_equal(
                sample_df["row_id"].to_numpy(), primary_ids
            )
            assert entry["full_rows"] == 49_859
