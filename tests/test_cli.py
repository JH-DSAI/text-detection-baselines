"""Tests for CLI option selection helpers and for the assembled command itself."""

import json
import logging
from pathlib import Path

import click
import numpy as np
import pytest

from text_detection_baselines import cli as cli_module
from text_detection_baselines.cli import (
    NAME_PATH,
    _configure_logging,
    _flatten_overall,
    _flatten_per_category,
    _raise_for_unavailable_dataset,
    _raise_for_unknown_names,
    _resolve_selection,
    _unique_preserve_order,
    _write_csv,
    export_results,
    main,
    render_console_tables,
)
from text_detection_baselines.datasets import DatasetSpec, register_file_dataset
from text_detection_baselines.models import (
    MODEL_REGISTRY,
    ModelOutput,
    ModelUnavailableError,
    TextDetector,
    register_model,
)
from text_detection_baselines.models.cache import SCORE_CACHE_PATH_ENV_VAR, resolve_score_cache_path


def test_resolve_selection_uses_defaults_when_not_all():
    selected = _resolve_selection(
        explicit_names=(),
        default_names=("gede",),
        all_names=("gede", "runtime"),
        runtime_names=(),
        include_all=False,
        excluded_names=(),
    )

    assert selected == ("gede",)


def test_resolve_selection_includes_runtime_registration():
    selected = _resolve_selection(
        explicit_names=(),
        default_names=("gede",),
        all_names=("gede", "runtime"),
        runtime_names=("runtime",),
        include_all=False,
        excluded_names=(),
    )

    assert selected == ("gede", "runtime")


def test_resolve_selection_excludes_by_name_case_insensitive():
    selected = _resolve_selection(
        explicit_names=("runtime",),
        default_names=("gede",),
        all_names=("gede", "runtime"),
        runtime_names=(),
        include_all=False,
        excluded_names=("GeDe",),
    )

    assert selected == ("runtime",)


def test_resolve_selection_can_remove_all_items():
    selected = _resolve_selection(
        explicit_names=(),
        default_names=("gede",),
        all_names=("gede",),
        runtime_names=(),
        include_all=False,
        excluded_names=("gede",),
    )

    assert selected == ()


def test_unique_preserve_order_deduplicates_case_insensitively():
    result = _unique_preserve_order(["A", "b", "a", "B", "c"])
    assert result == ("A", "b", "c")


def test_unique_preserve_order_empty():
    assert _unique_preserve_order([]) == ()


def test_resolve_selection_defaults_when_no_explicit():
    result = _resolve_selection(
        explicit_names=(),
        default_names=("d1", "d2"),
        all_names=("d1", "d2", "d3"),
        runtime_names=(),
        include_all=False,
        excluded_names=(),
    )
    assert result == ("d1", "d2")


def test_resolve_selection_all_overrides_defaults():
    result = _resolve_selection(
        explicit_names=(),
        default_names=("d1",),
        all_names=("d1", "d2", "d3"),
        runtime_names=(),
        include_all=True,
        excluded_names=(),
    )
    assert result == ("d1", "d2", "d3")


def test_resolve_selection_explicit_added_to_defaults():
    result = _resolve_selection(
        explicit_names=("d3",),
        default_names=("d1", "d2"),
        all_names=("d1", "d2", "d3"),
        runtime_names=(),
        include_all=False,
        excluded_names=(),
    )
    assert result == ("d1", "d2", "d3")


def test_resolve_selection_runtime_names_included_in_all():
    # runtime names are registered before _resolve_selection is called;
    # when include_all=True, all_names includes them.
    result = _resolve_selection(
        explicit_names=(),
        default_names=("d1",),
        all_names=("d1", "runtime-ds"),
        runtime_names=("runtime-ds",),
        include_all=True,
        excluded_names=(),
    )
    assert result == ("d1", "runtime-ds")


def test_resolve_selection_runtime_names_appended_when_not_in_all():
    # runtime_names added even when not in all_names (edge case where
    # all_names snapshot was taken before registration).
    result = _resolve_selection(
        explicit_names=(),
        default_names=(),
        all_names=(),
        runtime_names=("runtime-ds",),
        include_all=False,
        excluded_names=(),
    )
    assert result == ("runtime-ds",)


def test_resolve_selection_deduplicates_across_sources():
    result = _resolve_selection(
        explicit_names=("d1",),
        default_names=("d1", "d2"),
        all_names=("d1", "d2"),
        runtime_names=("d2",),
        include_all=False,
        excluded_names=(),
    )
    # d1 from defaults, d2 from defaults, runtime d2 deduped, explicit d1 deduped
    assert result == ("d1", "d2")


def test_resolve_selection_preserves_insertion_order():
    result = _resolve_selection(
        explicit_names=("z",),
        default_names=("a", "b"),
        all_names=("a", "b", "z"),
        runtime_names=(),
        include_all=False,
        excluded_names=(),
    )
    assert result == ("a", "b", "z")


def test_flatten_helpers():
    tree = {
        "overall": {"ds1": {"model-a": {"auroc": 0.8}}},
        "per-category": {"ds1": {"Cat1": {"model-a": {"tpr_at_tau": 0.9}}}},
    }
    overall_rows = _flatten_overall(tree)
    assert len(overall_rows) == 1
    assert overall_rows[0]["dataset"] == "ds1"
    assert overall_rows[0]["model"] == "model-a"
    assert overall_rows[0]["auroc"] == 0.8

    per_cat_rows = _flatten_per_category(tree)
    assert len(per_cat_rows) == 1
    assert per_cat_rows[0]["category"] == "Cat1"
    assert per_cat_rows[0]["tpr_at_tau"] == 0.9


def test_write_csv_writes_header_and_rows(tmp_path):
    path = tmp_path / "rows.csv"
    rows = [
        {"dataset": "ds1", "model": "m1", "auroc": 0.9},
        {"dataset": "ds2", "model": "m2", "auroc": 0.8},
    ]

    _write_csv(path, rows)

    content = path.read_text(encoding="utf-8")
    assert "dataset,model,auroc" in content
    assert "ds1,m1,0.9" in content
    assert "ds2,m2,0.8" in content


def test_write_csv_empty_rows_creates_empty_file(tmp_path):
    path = tmp_path / "rows.csv"

    _write_csv(path, [])

    assert path.read_text(encoding="utf-8") == ""


def test_export_results_writes_json_yaml_and_csv(tmp_path):
    tree = {
        "overall": {
            "ds1": {
                "m1": {
                    "auroc": 0.91,
                    "fpr_at_tau": 0.1,
                    "tpr_at_tau": 0.9,
                }
            }
        },
        "per-category": {
            "ds1": {
                "catA": {
                    "m1": {
                        "auroc": 0.95,
                        "fpr_at_tau": 0.05,
                        "tpr_at_tau": 0.94,
                    }
                }
            }
        },
    }

    export_results(output_dir=tmp_path, export_formats=("json", "yaml", "csv"), tree=tree)

    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "metrics.yaml").exists()
    assert (tmp_path / "overall-metrics.csv").exists()
    assert (tmp_path / "per-category-metrics.csv").exists()

    assert '"overall"' in (tmp_path / "metrics.json").read_text(encoding="utf-8")
    assert "per-category:" in (tmp_path / "metrics.yaml").read_text(encoding="utf-8")


def _table_rows(table):
    return list(zip(*[col._cells for col in table.columns], strict=False))


def _rows_by_header(table):
    """Map each rendered row to {column header: cell}.

    Keyed on headers rather than position so that adding a metric column does not
    invalidate assertions about unrelated columns.
    """
    headers = [col.header for col in table.columns]
    return [dict(zip(headers, cells, strict=True)) for cells in _table_rows(table)]


def test_render_console_tables_structure_and_metrics(monkeypatch):
    captured = []

    class DummyConsole:
        def __init__(self, record: bool = True):
            self.record = record

        def print(self, obj):
            captured.append(obj)

    monkeypatch.setattr(cli_module, "Console", DummyConsole)

    tree = {
        "overall": {
            "ds1": {
                "m1": {
                    "auroc": 0.91,
                    "auroc_at_1pct": 0.87,
                    "average_precision": 0.93,
                    "fpr_at_tau": 0.1,
                    "tpr_at_tau": 0.9,
                    "calibration_gap": 0.02,
                    "ood_percent": 0.03,
                    "tau": 0.5,
                    "normalized_scores": True,
                    "brier": 0.12,
                    "ece": 0.08,
                },
                "m2": {
                    "auroc": 0.75,
                    "auroc_at_1pct": None,
                    "average_precision": 0.81,
                    "fpr_at_tau": 0.2,
                    "tpr_at_tau": 0.7,
                    "calibration_gap": 0.05,
                    "ood_percent": 0.06,
                    "tau": 0.45,
                    "normalized_scores": False,
                },
            },
            "ds2": {
                "m1": {
                    "auroc": 0.88,
                    "auroc_at_1pct": 0.84,
                    "average_precision": 0.9,
                    "fpr_at_tau": 0.12,
                    "tpr_at_tau": 0.86,
                    "calibration_gap": 0.03,
                    "ood_percent": 0.04,
                    "tau": 0.52,
                    "normalized_scores": True,
                    "brier": 0.14,
                    "ece": 0.09,
                }
            },
        },
        "per-category": {
            "ds1": {
                "catA": {
                    "m1": {
                        "auroc": 0.92,
                        "auroc_at_1pct": 0.89,
                        "average_precision": 0.94,
                        "fpr_at_tau": 0.09,
                        "tpr_at_tau": 0.9,
                        "calibration_gap": 0.03,
                        "ood_percent": 0.02,
                        "n_samples": 10,
                        "normalized_scores": True,
                        "brier": 0.11,
                        "ece": 0.07,
                    },
                    "m2": {
                        "auroc": 0.74,
                        "auroc_at_1pct": 0.7,
                        "average_precision": 0.8,
                        "fpr_at_tau": 0.21,
                        "tpr_at_tau": 0.68,
                        "calibration_gap": 0.06,
                        "ood_percent": 0.07,
                        "n_samples": 10,
                        "normalized_scores": False,
                    },
                },
                "catB": {
                    "m1": {
                        "auroc": 0.9,
                        "auroc_at_1pct": 0.86,
                        "average_precision": 0.92,
                        "fpr_at_tau": 0.1,
                        "tpr_at_tau": 0.89,
                        "calibration_gap": 0.03,
                        "ood_percent": 0.03,
                        "n_samples": 8,
                        "normalized_scores": True,
                        "brier": 0.12,
                        "ece": 0.08,
                    }
                },
            }
        },
    }

    render_console_tables(tree)

    assert len(captured) == 3
    summary_rows = _rows_by_header(captured[0])
    calibration_rows = _rows_by_header(captured[1])
    per_category_rows = _rows_by_header(captured[2])

    # One row per (dataset, model) overall.
    assert len(summary_rows) == 3
    summary_by_key = {(row["dataset"], row["model"]): row for row in summary_rows}
    assert set(summary_by_key) == {("ds1", "m1"), ("ds1", "m2"), ("ds2", "m1")}

    assert summary_by_key[("ds1", "m1")] == {
        "dataset": "ds1",
        "model": "m1",
        "AUROC": "0.910",
        "AUROC@1%": "0.870",
        "AP": "0.930",
        "FPR@tau": "0.100",
        "TPR@tau": "0.900",
        "CalGap": "0.020",
        "OOD%": "0.030",
        "tau": "0.500",
    }
    # A model that reports no partial AUROC renders as a placeholder, not a crash.
    assert summary_by_key[("ds1", "m2")]["AUROC"] == "0.750"
    assert summary_by_key[("ds1", "m2")]["AUROC@1%"] == "-"
    assert summary_by_key[("ds1", "m2")]["AP"] == "0.810"
    assert summary_by_key[("ds2", "m1")]["AUROC"] == "0.880"
    assert summary_by_key[("ds2", "m1")]["tau"] == "0.520"

    # Calibration table has only normalized model rows.
    assert len(calibration_rows) == 2
    calibration_by_key = {(row["dataset"], row["model"]): row for row in calibration_rows}
    assert set(calibration_by_key) == {("ds1", "m1"), ("ds2", "m1")}
    assert calibration_by_key[("ds1", "m1")]["Brier"] == "0.120"
    assert calibration_by_key[("ds1", "m1")]["ECE"] == "0.080"
    assert calibration_by_key[("ds2", "m1")]["Brier"] == "0.140"
    assert calibration_by_key[("ds2", "m1")]["ECE"] == "0.090"

    # One row per (dataset, category, model).
    assert len(per_category_rows) == 3
    assert per_category_rows[0] == {
        "dataset": "ds1",
        "model": "m1",
        "category": "catA",
        "AUROC": "0.920",
        "AUROC@1%": "0.890",
        "AP": "0.940",
        "FPR@tau": "0.090",
        "TPR@tau": "0.900",
        "CalGap": "0.030",
        "OOD%": "0.020",
        "n": "10",
        "Brier": "0.110",
        "ECE": "0.070",
    }


def test_raise_for_unknown_names_accepts_known_names_case_insensitive():
    _raise_for_unknown_names(
        names=("GeDe",),
        valid_names=("gede", "other"),
        kind="dataset",
        param_hint="--dataset",
    )


def test_raise_for_unknown_names_raises_for_unknown_name():
    with pytest.raises(click.BadParameter) as exc_info:
        _raise_for_unknown_names(
            names=("missing",),
            valid_names=("gede", "other"),
            kind="dataset",
            param_hint="--dataset",
        )

    assert "Unknown dataset(s): missing. Valid options: gede, other" in str(exc_info.value)


def test_name_path_param_type_rejects_non_name_path():
    with pytest.raises(click.BadParameter) as exc_info:
        NAME_PATH.convert("invalid", param=None, ctx=None)

    assert "entries must look like NAME=PATH" in str(exc_info.value)


def test_name_path_param_type_rejects_missing_file(tmp_path):
    missing = tmp_path / "missing.json"

    with pytest.raises(click.BadParameter) as exc_info:
        NAME_PATH.convert(f"runtime={missing}", param=None, ctx=None)

    assert f"Dataset path does not exist: {missing}" in str(exc_info.value)


def test_name_path_param_type_parses_name_and_existing_path(tmp_path):
    data_path = tmp_path / "data.json"
    data_path.write_text("{}", encoding="utf-8")

    name, parsed_path = NAME_PATH.convert(f"runtime={data_path}", param=None, ctx=None)

    assert name == "runtime"
    assert parsed_path == Path(data_path)


def test_raise_for_unavailable_dataset_passes_for_a_present_file(tmp_path):
    path = tmp_path / "present.jsonl"
    path.write_text('{"answer":"a","label":"real"}\n', encoding="utf-8")
    spec = DatasetSpec(name="present", dataset_type="file", path=path)

    _raise_for_unavailable_dataset(spec)


def test_raise_for_unavailable_dataset_points_gede_at_the_prepare_command(tmp_path):
    spec = DatasetSpec(name="gede", dataset_type="file", path=tmp_path / "absent.jsonl")

    with pytest.raises(click.ClickException) as exc_info:
        _raise_for_unavailable_dataset(spec)

    message = str(exc_info.value)
    assert "prepare-gede" in message
    assert "datasets/README.md" in message
    assert str(tmp_path / "absent.jsonl") in message


def test_raise_for_unavailable_dataset_reports_other_datasets_plainly(tmp_path):
    spec = DatasetSpec(name="mine", dataset_type="file", path=tmp_path / "absent.jsonl")

    with pytest.raises(click.ClickException) as exc_info:
        _raise_for_unavailable_dataset(spec)

    assert "--register-file-dataset" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Keep ``main`` tests (below) cheap. Never pass ``-a``/``--all-models``: that
# selects ``smollm2``, which downloads model weights when built.
# ---------------------------------------------------------------------------

# Enough rows for both labels to appear in a single category, so ranking metrics are
# defined and the evaluation exercises a real path rather than a degenerate one.
_TINY_ROWS = [
    {"answer": "A short human answer.", "label": "real", "contribution_level": "Mixed"},
    {
        "answer": "Another human answer, a little longer than the first one.",
        "label": "real",
        "contribution_level": "Mixed",
    },
    {
        "answer": "In conclusion, a balanced approach is essential for all stakeholders.",
        "label": "fake",
        "contribution_level": "Mixed",
    },
    {
        "answer": "Furthermore it is important to consider the wider implications here.",
        "label": "fake",
        "contribution_level": "Mixed",
    },
]

# Narrows the run to a single model without relying on the default model list, which
# always contributes to the selection alongside any explicit --model.
_ONE_MODEL = ["--model", "dummy-norm", "--exclude-model", "dummy-raw", "--exclude-model", "length"]


@pytest.fixture
def tiny_dataset(tmp_path):
    """A four-row dataset file in the loader's default key layout."""
    path = tmp_path / "tiny.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in _TINY_ROWS), encoding="utf-8")
    return path


@pytest.fixture
def renamed_key_dataset(tmp_path):
    """A dataset file whose text field is ``text`` rather than the schema default ``answer``.

    Deliberately not in the default key layout: ``--text-key`` is what makes it loadable
    at all, so a run that ignored the flag fails rather than quietly passing.
    """
    rows = [
        {"text": f"sample text number {idx} written for the key-override test", "label": idx % 2} for idx in range(20)
    ]
    path = tmp_path / "mine.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_cli_help_lists_registered_datasets_and_models(runner):
    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0, result.output
    assert "demo" in result.output
    assert "length" in result.output


def test_cli_rejects_a_target_alpha_outside_the_unit_interval(runner):
    result = runner.invoke(main, ["--target-alpha", "1.5"])

    assert result.exit_code == 2
    assert "target-alpha" in result.stderr


@pytest.mark.parametrize(
    ("option", "kind"),
    [
        ("--dataset", "dataset"),
        ("--exclude-dataset", "dataset"),
        ("--model", "model"),
        ("--exclude-model", "model"),
    ],
)
def test_cli_rejects_unknown_names_on_every_selection_option(runner, option, kind):
    result = runner.invoke(main, [option, "nope"])

    assert result.exit_code == 2
    assert f"Unknown {kind}(s): nope" in result.stderr


def test_cli_rejects_excluding_every_dataset(runner):
    result = runner.invoke(main, ["--exclude-dataset", "demo"])

    assert result.exit_code == 2
    assert "No datasets selected" in result.stderr


def test_cli_rejects_excluding_every_model(runner):
    result = runner.invoke(
        main,
        ["--exclude-model", "dummy-norm", "--exclude-model", "dummy-raw", "--exclude-model", "length"],
    )

    assert result.exit_code == 2
    assert "No models selected" in result.stderr


def test_cli_evaluates_a_runtime_registered_dataset(runner, tmp_path, tiny_dataset, clean_registry):
    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"tiny={tiny_dataset}",
            "--exclude-dataset",
            "demo",
            *_ONE_MODEL,
            "--export",
            "json",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["overall"]) == {"tiny"}
    assert metrics["overall"]["tiny"]["dummy-norm"]["n_samples"] == 4


def test_cli_evaluates_the_default_dataset_and_exports(runner, tmp_path):
    result = runner.invoke(main, ["--export", "json", "--output-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))

    assert set(metrics) == {"overall", "per-category"}
    assert set(metrics["overall"]) == {"demo"}
    for model_metrics in metrics["overall"]["demo"].values():
        assert model_metrics["n_samples"] == 200
        assert model_metrics["n_human"] + model_metrics["n_machine"] == 200
        assert model_metrics["ood_percent"] > 0

    # Both slice shapes reach the per-category table: a two-class category where the
    # ranking metrics are defined, and single-label ones where they are not.
    categories = metrics["per-category"]["demo"]
    assert categories["Mixed"]["dummy-norm"]["auroc"] is not None
    assert categories["Human"]["dummy-norm"]["auroc"] is None


def test_cli_evaluates_the_one_question_dataset_by_name(runner, tmp_path):
    result = runner.invoke(
        main,
        [
            "--dataset",
            "demo-one-question",
            "--exclude-dataset",
            "demo",
            *_ONE_MODEL,
            "--export",
            "json",
            "--output-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["overall"]) == {"demo-one-question"}
    assert metrics["overall"]["demo-one-question"]["dummy-norm"]["n_samples"] == 11


def test_text_key_applies_to_a_runtime_registered_dataset(runner, tmp_path, renamed_key_dataset, clean_registry):
    """``--text-key`` must reach the loader for --register-file-dataset entries."""
    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"mine={renamed_key_dataset}",
            # Runtime registrations are always selected; drop the default so this
            # case exercises the registered file on its own.
            "--exclude-dataset",
            "demo",
            "--text-key",
            "text",
            "--export",
            "json",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["overall"]) == {"mine"}
    for model_metrics in metrics["overall"]["mine"].values():
        assert model_metrics["n_samples"] == 20


def test_question_key_applies_to_a_runtime_registered_dataset(runner, tmp_path, clean_registry):
    """``--question-key`` must reach the loader, which is what batches the models."""
    dataset = tmp_path / "prompted.jsonl"
    rows = [
        {"answer": "a human answer that runs on for a while", "label": "real", "prompt": "Q1"},
        {"answer": "another human answer, also reasonably long", "label": "real", "prompt": "Q2"},
        {"answer": "in conclusion, a balanced approach is essential", "label": "fake", "prompt": "Q1"},
        {"answer": "furthermore it is important to consider stakeholders", "label": "fake", "prompt": "Q2"},
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"mine={dataset}",
            "--exclude-dataset",
            "demo",
            "--model",
            "length",
            "--question-key",
            "prompt",
            "--export",
            "json",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["mine"]["length"]["n_samples"] == 4


def test_text_key_leaves_built_in_dataset_schemas_alone(runner, tmp_path, renamed_key_dataset, clean_registry):
    """The flag describes runtime files only; ``demo`` keeps its own ``answer`` field."""
    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"mine={renamed_key_dataset}",
            "--text-key",
            "text",
            "--export",
            "json",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["overall"]) == {"demo", "mine"}
    for model_metrics in metrics["overall"]["demo"].values():
        assert model_metrics["n_samples"] == 200


def test_cli_rejects_a_malformed_runtime_dataset_registration(runner):
    result = runner.invoke(main, ["--register-file-dataset", "no-equals-sign"])

    assert result.exit_code == 2
    assert "NAME=PATH" in result.stderr


def test_cli_rejects_a_runtime_dataset_whose_file_is_absent(runner, tmp_path):
    missing = tmp_path / "absent.jsonl"

    result = runner.invoke(main, ["--register-file-dataset", f"tiny={missing}"])

    assert result.exit_code == 2
    assert str(missing) in result.stderr


def test_cli_writes_every_requested_export_format(runner, tmp_path, tiny_dataset, clean_registry):
    output_dir = tmp_path / "out"

    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"tiny={tiny_dataset}",
            "--exclude-dataset",
            "demo",
            *_ONE_MODEL,
            "--export",
            "json",
            "--export",
            "yaml",
            "--export",
            "csv",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    written = {path.name for path in output_dir.iterdir()}
    assert written == {"metrics.json", "metrics.yaml", "overall-metrics.csv", "per-category-metrics.csv"}


def test_cli_reports_an_unavailable_dataset_without_a_traceback(runner, tmp_path, clean_registry):
    # Re-registering 'gede' at a path that does not exist is the in-process equivalent
    # of never having run prepare-gede; the registry is otherwise populated at import.
    register_file_dataset(name="gede", path=tmp_path / "never-prepared.jsonl")

    result = runner.invoke(main, ["--dataset", "gede", "--exclude-dataset", "demo", *_ONE_MODEL])

    # A ClickException, which click reports as exit 1, not an unhandled FileNotFoundError.
    assert result.exit_code == 1
    assert "prepare-gede" in result.stderr
    assert "Traceback" not in result.output


def test_cli_can_run_twice_in_one_process(runner, tmp_path, tiny_dataset, clean_registry):
    # Regression guard: main() used to call logging.basicConfig, which bound a handler
    # to the first invocation's stream and silently swallowed later runs' log output.
    #
    # Clearing the root handlers is what makes that observable. basicConfig is a no-op
    # whenever the root logger already has handlers, and pytest's logging plugin installs
    # several handlers before tests run, so a stray basicConfig call would do nothing
    # without us clearing root handlers first.  The autouse _restore_root_logger fixture
    # in conftest puts pytest's logging handlers back afterwards.
    root = logging.getLogger()
    root.handlers[:] = []

    for run in ("first", "second"):
        result = runner.invoke(
            main,
            [
                "--register-file-dataset",
                f"tiny={tiny_dataset}",
                "--exclude-dataset",
                "demo",
                *_ONE_MODEL,
                "--export",
                "json",
                "--output-dir",
                str(tmp_path / run),
            ],
        )

        assert result.exit_code == 0, result.output
        assert (tmp_path / run / "metrics.json").is_file()

    assert root.handlers == [], f"the command body configured the root logger: {root.handlers}"


def test_logging_setup_keeps_the_azure_sdks_to_warnings():
    # The SDKs' HTTP logging policy logs each request at INFO, with its headers.
    http_logger = logging.getLogger("azure.core.pipeline.policies.http_logging_policy")
    azure_logger = logging.getLogger("azure")
    level = azure_logger.level
    try:
        _configure_logging()

        assert not http_logger.isEnabledFor(logging.INFO)
        assert http_logger.isEnabledFor(logging.WARNING)
    finally:
        azure_logger.setLevel(level)


def test_cli_reports_an_unloadable_dataset_before_running_any_model(
    runner, tmp_path, tiny_dataset, clean_registry, caplog
):
    caplog.set_level(logging.INFO)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"answer": "a", "label": "real"}\n{"answer": "b",\n', encoding="utf-8")

    result = runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"tiny={tiny_dataset}",
            "--register-file-dataset",
            f"bad={bad}",
            "--exclude-dataset",
            "demo",
            *_ONE_MODEL,
        ],
    )

    # A ClickException, which click reports as exit 1 with the message on stderr.
    assert result.exit_code == 1
    assert "Dataset 'bad' could not be loaded" in result.stderr
    assert "Invalid JSON on line 2" in result.stderr
    # Not even on 'tiny', which comes first and is fine.
    assert not any("Evaluating" in record.getMessage() for record in caplog.records)


def test_cli_reports_a_dataset_with_one_label(runner, tmp_path, clean_registry):
    rows = [row for row in _TINY_ROWS if row["label"] == "real"]
    path = tmp_path / "human-only.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = runner.invoke(
        main, ["--register-file-dataset", f"human-only={path}", "--exclude-dataset", "demo", *_ONE_MODEL]
    )

    assert result.exit_code == 1
    assert "has only human labels" in result.stderr


# Safe to run in process despite AGENTS.md's caution about azure-batch: both
# failures happen before any Azure client is built, and conftest hides the
# developer's own TDB_* settings, so nothing reaches the network. The default
# models stay selected, ahead of azure-batch, so that the tests can check that
# none of them runs before the failure is reported.
_WITH_AZURE = ["--model", "azure-batch"]


@pytest.fixture
def tiny_dataset_with_question(tmp_path):
    """:data:`_TINY_ROWS` with a question, which azure-batch requires."""
    path = tmp_path / "tiny-with-question.jsonl"
    path.write_text(
        "".join(json.dumps(dict(row, question="Should homework be banned?")) + "\n" for row in _TINY_ROWS),
        encoding="utf-8",
    )
    return path


def test_cli_reports_missing_azure_sdks_before_running_any_model(
    runner, tiny_dataset_with_question, clean_registry, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", lambda name: None)

    result = runner.invoke(
        main,
        ["--register-file-dataset", f"tiny={tiny_dataset_with_question}", "--exclude-dataset", "demo", *_WITH_AZURE],
    )

    assert result.exit_code == 1
    assert "Model 'azure-batch' cannot run" in result.stderr
    assert "pixi run -e azure" in result.stderr
    assert not any("Evaluating" in record.getMessage() for record in caplog.records)


def test_cli_reports_missing_azure_configuration_before_running_any_model(
    runner, tiny_dataset_with_question, clean_registry, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    # The SDKs are reported present, so the next check, the configuration, fails.
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", lambda name: object())

    result = runner.invoke(
        main,
        ["--register-file-dataset", f"tiny={tiny_dataset_with_question}", "--exclude-dataset", "demo", *_WITH_AZURE],
    )

    assert result.exit_code == 1
    assert "Model 'azure-batch' cannot run" in result.stderr
    assert "TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL" in result.stderr
    assert not any("Evaluating" in record.getMessage() for record in caplog.records)


def test_cli_rejects_answers_without_a_question_before_running_any_model(runner, tiny_dataset, clean_registry, caplog):
    caplog.set_level(logging.INFO)

    # The stub models stay selected: they accept answers without a question,
    # but must not run ahead of the failure either.
    result = runner.invoke(
        main,
        ["--register-file-dataset", f"tiny={tiny_dataset}", "--exclude-dataset", "demo", *_WITH_AZURE],
    )

    assert result.exit_code == 1
    assert "needs a question for every answer, but 4 of 4 answers in dataset 'tiny'" in result.stderr
    assert not any("Evaluating" in record.getMessage() for record in caplog.records)


class _CachingProbe(TextDetector):
    """A detector that keeps a score cache as the expensive ones do, recording each answer it scores."""

    def __init__(self, scored: list[str]) -> None:
        super().__init__("caching-probe", normalized_scores=False, ood_margin=0.0, seed=0)
        self.scored = scored

    def predict(self, question: str, answers: list[str]) -> ModelOutput:
        scores = []
        for text in answers:
            score = self.score_cache.get("probe", {"text": text}) if self.score_cache is not None else None
            if score is None:
                score = float(len(text))
                self.scored.append(text)
                if self.score_cache is not None:
                    self.score_cache.put("probe", {"text": text}, score)
            scores.append(score)
        return ModelOutput(
            scores=np.array(scores),
            predictions=np.zeros(len(answers), dtype=int),
            ood_flags=np.zeros(len(answers), dtype=bool),
        )


@pytest.fixture
def probe_scored():
    """Register :class:`_CachingProbe` for the test, returning the answers it scores."""
    scored: list[str] = []
    register_model("caching-probe", lambda ood_margin, seed: _CachingProbe(scored), is_default=False)
    try:
        yield scored
    finally:
        MODEL_REGISTRY.pop("caching-probe", None)


def _invoke_probe(runner, tiny_dataset, model, *args):
    """Run the CLI on the tiny dataset with *model*, a registered probe, as the only model."""
    return runner.invoke(
        main,
        [
            "--register-file-dataset",
            f"tiny={tiny_dataset}",
            "--exclude-dataset",
            "demo",
            "--model",
            model,
            *[arg for name in ("dummy-norm", "dummy-raw", "length") for arg in ("--exclude-model", name)],
            *args,
        ],
    )


def _run_probe(runner, tiny_dataset, model, *args):
    result = _invoke_probe(runner, tiny_dataset, model, *args)
    assert result.exit_code == 0, result.output


def test_cli_reuses_cached_scores_on_a_later_run(runner, tiny_dataset, clean_registry, probe_scored, caplog):
    caplog.set_level(logging.INFO)
    _run_probe(runner, tiny_dataset, "caching-probe")
    probe_scored.clear()
    caplog.clear()

    _run_probe(runner, tiny_dataset, "caching-probe")

    assert probe_scored == []
    assert f"Score cache {resolve_score_cache_path()}: read 4 entries, wrote 0" in caplog.text


def test_cli_cache_refresh_rescores_everything(runner, tiny_dataset, clean_registry, probe_scored):
    _run_probe(runner, tiny_dataset, "caching-probe")
    probe_scored.clear()

    _run_probe(runner, tiny_dataset, "caching-probe", "--cache", "refresh")

    assert len(probe_scored) == 4


def test_cli_cache_off_neither_reads_nor_writes_the_cache(runner, tiny_dataset, clean_registry, probe_scored):
    _run_probe(runner, tiny_dataset, "caching-probe", "--cache", "off")
    _run_probe(runner, tiny_dataset, "caching-probe", "--cache", "off")

    assert len(probe_scored) == 8
    assert not resolve_score_cache_path().exists()


def test_cli_names_a_score_cache_it_cannot_open_and_how_to_avoid_it(
    runner, tiny_dataset, clean_registry, probe_scored, monkeypatch, tmp_path
):
    not_a_directory = tmp_path / "not-a-directory"
    not_a_directory.write_text("")
    monkeypatch.setenv(SCORE_CACHE_PATH_ENV_VAR, str(not_a_directory / "scores.sqlite3"))

    result = _invoke_probe(runner, tiny_dataset, "caching-probe")

    assert result.exit_code == 1
    assert str(not_a_directory / "scores.sqlite3") in result.stderr
    assert SCORE_CACHE_PATH_ENV_VAR in result.stderr
    assert "--cache off" in result.stderr
    assert probe_scored == []


class _UnavailableWhenScoringProbe(TextDetector):
    """A detector that passes the up-front availability check, then finds it cannot run when it scores."""

    def __init__(self) -> None:
        super().__init__("unavailable-probe", normalized_scores=False, ood_margin=0.0, seed=0)

    def predict(self, question: str, answers: list[str]) -> ModelOutput:
        raise ModelUnavailableError("the scoring service went away")


@pytest.fixture
def unavailable_probe():
    """Register :class:`_UnavailableWhenScoringProbe` for the test."""
    register_model("unavailable-probe", lambda ood_margin, seed: _UnavailableWhenScoringProbe(), is_default=False)
    try:
        yield
    finally:
        MODEL_REGISTRY.pop("unavailable-probe", None)


def test_cli_reports_a_model_that_finds_it_cannot_run_only_when_scoring(
    runner, tiny_dataset, clean_registry, unavailable_probe, caplog
):
    caplog.set_level(logging.INFO)

    result = _invoke_probe(runner, tiny_dataset, "unavailable-probe")

    assert result.exit_code == 1
    assert "Model 'unavailable-probe' cannot run: the scoring service went away" in result.stderr
    # The up-front check reports the same message, so this shows it came from scoring.
    assert any("Evaluating model=unavailable-probe" in record.getMessage() for record in caplog.records)
