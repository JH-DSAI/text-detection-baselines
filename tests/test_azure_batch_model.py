"""Tests for the Azure ML batch endpoint detector.

The detector tests drive it through a fake :class:`BatchEndpointClient`: the
real one needs credentials and a multi-minute remote job, and what is worth
testing there is the mapping between the endpoint's verdict records and
``ModelOutput``, not the Azure SDK. The real client's own tests stub the SDK
handles and check only the request it builds.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from text_detection_baselines.models import build_model
from text_detection_baselines.models.azure_batch import (
    AzureBatchConfig,
    AzureBatchDetector,
    AzureMLBatchClient,
    MissingConfigurationError,
    MissingDependencyError,
    TransientEndpointError,
    parse_analysis_reports,
)

_ENV = {
    "TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL": "https://example.blob.core.windows.net",
    "TDB_AZURE_BATCH_STORAGE_CONTAINER": "container-1",
    "TDB_AZURE_BATCH_DATASTORE_NAME": "workspaceblobstore",
    "TDB_AZURE_BATCH_ML_SUBSCRIPTION_ID": "sub-1",
    "TDB_AZURE_BATCH_ML_RESOURCE_GROUP": "rg-1",
    "TDB_AZURE_BATCH_ML_WORKSPACE_NAME": "ws-1",
}

_QUESTION = "Should children be taught to compete or to co-operate?"


def _record(submission_id, decision, *, score=0.9, tau=0.7, is_flagged=None, inconclusive_reason=None):
    """One ``analysis_reports/<doc_id>.json`` payload."""
    return {
        "schema_version": "1.2",
        "submission_id": submission_id,
        "decision": decision,
        "is_flagged": (decision == "Flag for review") if is_flagged is None else is_flagged,
        "score": score,
        "tau": tau,
        "n_windows": 4,
        "inconclusive_reason": inconclusive_reason,
    }


class FakeClient:
    """Records what was submitted and cancelled, and replays canned statuses and verdicts.

    A status that is an exception is raised rather than returned. The last status
    repeats for as long as the job is polled.
    """

    def __init__(self, records, statuses=("Completed",), cancel_error=None):
        self.records = records
        self.statuses = list(statuses)
        self.cancel_error = cancel_error
        self.submissions = []
        self.status_calls = 0
        self.cancelled = []

    def submit(self, *, question, word_count, answers):
        self.submissions.append({"question": question, "word_count": word_count, "answers": answers})
        return f"job-{len(self.submissions)}"

    def job_status(self, job_name):
        self.status_calls += 1
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(status, BaseException):
            raise status
        return status

    def cancel(self, job_name):
        self.cancelled.append(job_name)
        if self.cancel_error is not None:
            raise self.cancel_error

    def download_results(self, job_name):
        return self.records


def _config(**overrides):
    """A config built directly, so no environment is involved."""
    return AzureBatchConfig(
        storage_account_url="https://example.blob.core.windows.net",
        storage_container="container-1",
        datastore_name="workspaceblobstore",
        ml_subscription_id="sub-1",
        ml_resource_group="rg-1",
        ml_workspace_name="ws-1",
        **overrides,
    )


def _detector(client, **config_overrides):
    return AzureBatchDetector(
        model_name="azure-batch",
        normalized_scores=False,
        ood_margin=0.08,
        seed=7,
        config=_config(**config_overrides),
        client=client,
    )


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch):
    """Stand in for the module's clock, so job polling never really sleeps.

    ``sleep`` advances ``monotonic`` instead, which lets the polling tests use
    real intervals and timeouts and still finish at once.
    """
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(
        "text_detection_baselines.models.azure_batch.time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )
    return clock


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_config_from_env_reads_the_prefixed_variables(monkeypatch):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)

    config = AzureBatchConfig.from_env()

    assert config.ml_subscription_id == "sub-1"
    assert config.storage_container == "container-1"
    assert config.endpoint_name == "text-detection-batch-proc-test"
    assert config.deployment_name is None
    assert config.assignment_default_word_count == 300
    assert config.max_batch_size is None


def test_config_from_env_reads_the_job_settings(monkeypatch):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TDB_AZURE_BATCH_POLL_INTERVAL_SECONDS", "5")
    monkeypatch.setenv("TDB_AZURE_BATCH_TIMEOUT_SECONDS", "600")
    monkeypatch.setenv("TDB_AZURE_BATCH_MAX_BATCH_SIZE", "50")

    config = AzureBatchConfig.from_env()

    assert (config.poll_interval_seconds, config.timeout_seconds, config.max_batch_size) == (5.0, 600.0, 50)


def test_config_from_env_reads_the_reports_dir(monkeypatch, tmp_path):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TDB_AZURE_BATCH_REPORTS_DIR", str(tmp_path))

    assert AzureBatchConfig.from_env().reports_dir == tmp_path


def test_config_from_env_reports_every_missing_variable_at_once(monkeypatch):
    monkeypatch.setenv("TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL", "https://example.blob.core.windows.net")

    with pytest.raises(MissingConfigurationError) as excinfo:
        AzureBatchConfig.from_env()

    message = str(excinfo.value)
    assert "TDB_AZURE_BATCH_ML_SUBSCRIPTION_ID" in message
    assert "TDB_AZURE_BATCH_DATASTORE_NAME" in message
    assert "TDB_AZURE_BATCH_STORAGE_CONTAINER" in message
    assert "TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL" not in message


def test_config_from_env_treats_a_blank_variable_as_unset(monkeypatch):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TDB_AZURE_BATCH_ML_WORKSPACE_NAME", "")

    with pytest.raises(MissingConfigurationError, match="TDB_AZURE_BATCH_ML_WORKSPACE_NAME"):
        AzureBatchConfig.from_env()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("TDB_AZURE_BATCH_ASSIGNMENT_DEFAULT_WORD_COUNT", "0"),
        ("TDB_AZURE_BATCH_POLL_INTERVAL_SECONDS", "0"),
        ("TDB_AZURE_BATCH_TIMEOUT_SECONDS", "-60"),
        # Zero would otherwise read as "no limit", and a negative size would
        # submit nothing at all.
        ("TDB_AZURE_BATCH_MAX_BATCH_SIZE", "0"),
        ("TDB_AZURE_BATCH_MAX_BATCH_SIZE", "-2"),
    ],
)
def test_config_rejects_non_positive_numbers(monkeypatch, variable, value):
    for name, env_value in _ENV.items():
        monkeypatch.setenv(name, env_value)
    monkeypatch.setenv(variable, value)

    with pytest.raises(MissingConfigurationError, match=rf"{variable} \(input should be greater than 0\)"):
        AzureBatchConfig.from_env()


def test_config_rejects_a_non_numeric_word_count(monkeypatch):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TDB_AZURE_BATCH_ASSIGNMENT_DEFAULT_WORD_COUNT", "many")

    with pytest.raises(MissingConfigurationError, match="valid integer"):
        AzureBatchConfig.from_env()


def test_config_from_env_reads_a_dotenv_file_shared_with_other_settings(dotenv):
    # The package-wide settings and unrelated tooling share the file; neither
    # their keys nor a blank placeholder may be reported as a problem here.
    dotenv(
        *(f"{name}={value}" for name, value in _ENV.items()),
        "TDB_AZURE_BATCH_MAX_BATCH_SIZE=",
        "TDB_GEDE_PATH=/data/gede_essays.jsonl",
        "UNRELATED_TOOL_TOKEN=abc",
    )

    config = AzureBatchConfig.from_env()

    assert config.ml_workspace_name == "ws-1"
    assert config.max_batch_size is None


def test_config_from_env_reports_an_unrecognised_dotenv_variable(dotenv):
    # A misspelled key would otherwise leave its field at the default without a word.
    dotenv(*(f"{name}={value}" for name, value in _ENV.items()), "TDB_AZURE_BATCH_STORAGE_CONTANER=mine")

    # Word boundaries, so the name with its prefix doubled would not also match.
    with pytest.raises(MissingConfigurationError, match=r"\bTDB_AZURE_BATCH_STORAGE_CONTANER\b"):
        AzureBatchConfig.from_env()


def test_detector_is_registered_but_not_a_default():
    from text_detection_baselines.models import get_default_model_names, list_registered_models

    assert "azure-batch" in list_registered_models()
    assert "azure-batch" not in get_default_model_names()


def _parent_package_missing(name):
    raise ModuleNotFoundError(f"No module named {name.split('.')[0]!r}")


@pytest.mark.parametrize("find_spec", [lambda name: None, _parent_package_missing], ids=["module", "parent"])
def test_missing_sdks_are_reported_with_how_to_install_them(monkeypatch, find_spec):
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", find_spec)
    detector = AzureBatchDetector(
        model_name="azure-batch", normalized_scores=False, ood_margin=0.08, seed=7, config=_config()
    )

    with pytest.raises(MissingDependencyError, match=r"pixi run -e azure main"):
        detector.predict(_QUESTION, ["a"])


def test_check_available_reports_missing_sdks(monkeypatch):
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", lambda name: None)
    detector = AzureBatchDetector(
        model_name="azure-batch", normalized_scores=False, ood_margin=0.08, seed=7, config=_config()
    )

    with pytest.raises(MissingDependencyError, match=r"pixi run -e azure main"):
        detector.check_available()


def test_check_available_reports_missing_configuration(monkeypatch):
    # The SDKs are reported present, so the next check, the configuration, fails.
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", lambda name: object())
    detector = build_model("azure-batch", ood_margin=0.05, seed=1)

    with pytest.raises(MissingConfigurationError, match="TDB_AZURE_BATCH_STORAGE_ACCOUNT_URL"):
        detector.check_available()


def test_check_available_reads_the_configuration_even_with_a_client():
    detector = AzureBatchDetector(
        model_name="azure-batch", normalized_scores=False, ood_margin=0.08, seed=7, client=FakeClient({})
    )

    with pytest.raises(MissingConfigurationError):
        detector.check_available()


def test_check_available_does_not_import_the_sdks(monkeypatch):
    # The check runs for every selected model before any is evaluated, so it must
    # not cost an SDK import, let alone a credential or a request. A ``None`` in
    # ``sys.modules`` makes importing that module raise.
    monkeypatch.setattr("text_detection_baselines.models.azure_batch.find_spec", lambda name: object())
    for name in ("azure", "azure.ai.ml", "azure.identity", "azure.storage.blob"):
        monkeypatch.setitem(sys.modules, name, None)
    detector = AzureBatchDetector(
        model_name="azure-batch", normalized_scores=False, ood_margin=0.08, seed=7, config=_config()
    )

    detector.check_available()


def test_build_model_does_not_touch_the_environment():
    # Construction must stay cheap and credential-free: the CLI builds every
    # selected model before any dataset is scored. The autouse fixture has
    # cleared the environment, so a config read here would raise.
    model = build_model("azure-batch", ood_margin=0.05, seed=1)
    assert isinstance(model, AzureBatchDetector)
    assert model.normalized_scores is False


# ---------------------------------------------------------------------------
# Verdict mapping
# ---------------------------------------------------------------------------


def test_predict_maps_decisions_to_predictions_and_ood_flags():
    client = FakeClient(
        {
            "000000.txt": _record("000000.txt", "No action", score=0.40, tau=0.70),
            "000001.txt": _record("000001.txt", "Flag for review", score=0.95, tau=0.70),
            "000002.txt": _record(
                "000002.txt",
                "Inconclusive",
                score=0.0,
                tau=0.0,
                inconclusive_reason={"code": "too_short", "explanation": "…"},
            ),
        },
    )
    output = _detector(client).predict(_QUESTION, ["a", "b", "c"])

    np.testing.assert_array_equal(output.predictions, [0, 1, 0])
    np.testing.assert_array_equal(output.ood_flags, [False, False, True])
    # score - tau: the per-document threshold is what makes raw scores
    # incomparable across submissions.
    np.testing.assert_allclose(output.scores, [-0.30, 0.25, 0.0])


def test_predict_prefers_the_explicit_is_flagged_field():
    # ``is_flagged`` is the authoritative field; a decision string this package
    # does not recognize must not silently read as "not flagged".
    client = FakeClient({"000000.txt": _record("000000.txt", "Raise alert", is_flagged=True)})
    output = _detector(client).predict(_QUESTION, ["a"])
    np.testing.assert_array_equal(output.predictions, [1])


def test_predict_sends_the_question_as_the_assignment():
    client = FakeClient({"000000.txt": _record("000000.txt", "No action")})
    _detector(client).predict(_QUESTION, ["a"])

    submission = client.submissions[0]
    assert submission["question"] == _QUESTION
    assert submission["word_count"] == 300
    assert list(submission["answers"]) == ["000000.txt"]


def test_predict_requires_a_question():
    client = FakeClient({})
    with pytest.raises(ValueError, match="requires an assignment question"):
        _detector(client).predict("   ", ["a"])


def test_predict_with_no_answers_makes_no_remote_call():
    client = FakeClient({})
    output = _detector(client).predict(_QUESTION, [])
    assert output.scores.shape == (0,)
    assert client.submissions == []


def test_predict_raises_when_a_verdict_is_missing():
    # The pipeline emits one record per input file, including files it declined
    # to score, so a gap means results cannot be aligned with inputs.
    client = FakeClient({"000000.txt": _record("000000.txt", "No action")})
    with pytest.raises(RuntimeError, match="no verdict for 1 of 2"):
        _detector(client).predict(_QUESTION, ["a", "b"])


@pytest.mark.parametrize("field", ["score", "tau"])
def test_predict_raises_when_a_scored_verdict_has_no_margin(field):
    # A stand-in margin would go into AUROC and AP as if it were real.
    records = {f"{i:06d}.txt": _record(f"{i:06d}.txt", "No action") for i in range(2)}
    records["000001.txt"][field] = None
    client = FakeClient(records)

    with pytest.raises(
        RuntimeError, match=r"no score or tau for 1 of 2 submission\(s\) not marked Inconclusive: 000001.txt"
    ):
        _detector(client).predict(_QUESTION, ["a", "b"])


def test_predict_accepts_an_inconclusive_verdict_without_a_margin():
    # The pipeline leaves the score out for a submission it declined to score.
    record = _record("000000.txt", "Inconclusive", inconclusive_reason={"code": "too_short", "explanation": "…"})
    record["score"] = record["tau"] = None
    client = FakeClient({"000000.txt": record})

    output = _detector(client).predict(_QUESTION, ["a"])

    np.testing.assert_array_equal(output.ood_flags, [True])
    np.testing.assert_array_equal(output.scores, [0.0])


def test_predict_chunks_large_batches_and_keeps_row_order():
    records = {f"{i:06d}.txt": _record(f"{i:06d}.txt", "No action", score=i / 10, tau=0.0) for i in range(5)}
    client = FakeClient(records)
    output = _detector(client, max_batch_size=2).predict(_QUESTION, ["a", "b", "c", "d", "e"])

    assert len(client.submissions) == 3
    # Filenames stay globally indexed across chunks, so chunk two is 2 and 3.
    assert list(client.submissions[1]["answers"]) == ["000002.txt", "000003.txt"]
    np.testing.assert_allclose(output.scores, [0.0, 0.1, 0.2, 0.3, 0.4])


# ---------------------------------------------------------------------------
# Job polling
# ---------------------------------------------------------------------------


def test_wait_polls_until_the_job_completes():
    client = FakeClient(
        {"000000.txt": _record("000000.txt", "No action")}, statuses=["Running", "Running", "Completed"]
    )
    _detector(client).predict(_QUESTION, ["a"])
    assert client.status_calls == 3
    assert client.cancelled == []


def test_failed_job_raises_without_being_cancelled():
    # The job is already over, so there is nothing to cancel.
    client = FakeClient({}, statuses=["Failed"])
    with pytest.raises(RuntimeError, match="ended in state 'Failed'"):
        _detector(client).predict(_QUESTION, ["a"])
    assert client.cancelled == []


def test_job_that_never_finishes_times_out_and_is_cancelled(fake_clock):
    # Otherwise it would keep running, and billing, with nothing waiting for it.
    client = FakeClient({}, statuses=["Running"])
    with pytest.raises(RuntimeError, match="did not finish within 90s"):
        _detector(client, poll_interval_seconds=30, timeout_seconds=90).predict(_QUESTION, ["a"])
    # Checked at 0, 30, 60, and 90 seconds.
    assert client.status_calls == 4
    assert fake_clock.now == 90
    assert client.cancelled == ["job-1"]


def _state_logs(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Batch job job-1 is")]


def test_unchanged_state_is_logged_less_and_less_often(caplog):
    caplog.set_level(logging.INFO)
    client = FakeClient(
        {"000000.txt": _record("000000.txt", "No action")},
        statuses=["Queued", *["Running"] * 16, "Completed"],
    )
    _detector(client, poll_interval_seconds=30).predict(_QUESTION, ["a"])
    # Running is polled from 30s to 480s, which is 450s in that state.
    assert _state_logs(caplog) == [
        "Batch job job-1 is Queued",
        "Batch job job-1 is Running",
        "Batch job job-1 is still Running after 30s",
        "Batch job job-1 is still Running after 60s",
        "Batch job job-1 is still Running after 120s",
        "Batch job job-1 is still Running after 240s",
    ]


def test_state_change_is_logged_and_restarts_the_backoff(caplog):
    caplog.set_level(logging.INFO)
    client = FakeClient(
        {"000000.txt": _record("000000.txt", "No action")},
        statuses=["Running", "Running", "Running", "NotResponding", "NotResponding", "Running", "Completed"],
    )
    _detector(client, poll_interval_seconds=30).predict(_QUESTION, ["a"])
    assert _state_logs(caplog) == [
        "Batch job job-1 is Running",
        "Batch job job-1 is still Running after 30s",
        "Batch job job-1 is still Running after 60s",
        "Batch job job-1 is NotResponding",
        "Batch job job-1 is still NotResponding after 30s",
        "Batch job job-1 is Running",
    ]


def test_interrupted_wait_cancels_the_job():
    client = FakeClient({}, statuses=[KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        _detector(client).predict(_QUESTION, ["a"])
    assert client.cancelled == ["job-1"]


def test_transient_status_errors_are_polled_through():
    client = FakeClient(
        {"000000.txt": _record("000000.txt", "No action")},
        statuses=[TransientEndpointError("connection reset"), "Running", "Completed"],
    )
    _detector(client).predict(_QUESTION, ["a"])
    assert client.status_calls == 3
    assert client.cancelled == []


def test_transient_status_errors_still_time_out():
    client = FakeClient({}, statuses=[TransientEndpointError("host unreachable")])
    with pytest.raises(RuntimeError, match="did not finish within"):
        _detector(client).predict(_QUESTION, ["a"])
    assert client.cancelled == ["job-1"]


def test_other_status_errors_end_the_wait_and_cancel_the_job():
    # Not known to clear up on its own, but the job itself may still be running.
    client = FakeClient({}, statuses=[PermissionError("token expired")])
    with pytest.raises(PermissionError):
        _detector(client).predict(_QUESTION, ["a"])
    assert client.cancelled == ["job-1"]


def test_failed_cancel_is_logged_and_keeps_the_original_error(caplog):
    client = FakeClient({}, statuses=["Running"], cancel_error=RuntimeError("network down"))
    with pytest.raises(RuntimeError, match="did not finish within"):
        _detector(client).predict(_QUESTION, ["a"])
    # Named in the log so the job can be cancelled by hand.
    assert "Could not cancel batch job job-1" in caplog.text


# ---------------------------------------------------------------------------
# Endpoint request
# ---------------------------------------------------------------------------


def _stub_azure_core_exceptions(monkeypatch):
    """Install stand-ins for the azure-core exceptions, which the dev environment lacks."""
    module = ModuleType("azure.core.exceptions")

    class HttpResponseError(Exception):
        def __init__(self, message="", status_code=None, error_code=None):
            super().__init__(message)
            self.status_code = status_code
            self.error_code = error_code

    module.ServiceRequestError = type("ServiceRequestError", (Exception,), {})
    module.ServiceResponseError = type("ServiceResponseError", (Exception,), {})
    module.HttpResponseError = HttpResponseError
    module.ResourceExistsError = type("ResourceExistsError", (HttpResponseError,), {})
    monkeypatch.setitem(sys.modules, "azure.core.exceptions", module)
    return module


_ANSWERS = {"000000.txt": "first answer", "000001.txt": "second answer"}

_INPUTS_FOLDER = r"text-detection-baselines/inputs/[0-9a-f]{64}"


def _submit(
    monkeypatch,
    config,
    *,
    question=_QUESTION,
    word_count=300,
    answers=_ANSWERS,
    existing=(),
    refused_paths=(),
    refusal=("ResourceExistsError", 409, "BlobAlreadyExists"),
    ml_client=None,
):
    """Run :meth:`AzureMLBatchClient.submit` against stub SDK handles.

    *existing* and *refused_paths* are paths relative to the folder the inputs
    are uploaded to, such as ``assignment.json``, so a test can name them
    without knowing the content hash in the folder's name.

    Args:
        existing:  Files the folder already holds when it is listed.
        refused_paths: Files whose upload is refused. By default the refusal is
            the one for a blob some other writer uploaded after the listing.
        refusal: The exception name, HTTP status and storage error code of
            those refusals.
        ml_client: The Azure ML handle, for a test that inspects it itself.

    Returns:
        A namespace of the job name, the uploads attempted as blob name to bytes,
        the keyword arguments of every upload attempted, the blob names whose
        upload was refused, the keyword arguments the endpoint was invoked with,
        and the folder the inputs were uploaded to.
    """
    # The azure extra is not installed in the dev environment. ``Input`` is a
    # plain record here, so the test sees exactly what each input was given.
    azure_ml = ModuleType("azure.ai.ml")
    azure_ml.Input = SimpleNamespace
    monkeypatch.setitem(sys.modules, "azure.ai.ml", azure_ml)
    exceptions = _stub_azure_core_exceptions(monkeypatch)

    refused = []
    error_name, status_code, error_code = refusal

    def upload_blob(*, name, data, overwrite):
        if any(name.endswith(f"/{path}") for path in refused_paths):
            refused.append(name)
            raise getattr(exceptions, error_name)(error_code, status_code=status_code, error_code=error_code)

    container = MagicMock()
    # Listed under the folder's own prefix, which ends in a slash.
    container.list_blobs.side_effect = lambda name_starts_with: [
        SimpleNamespace(name=f"{name_starts_with}{path}") for path in existing
    ]
    container.upload_blob.side_effect = upload_blob
    blob_service = MagicMock()
    blob_service.get_container_client.return_value = container
    ml_client = ml_client or MagicMock()
    ml_client.batch_endpoints.invoke.return_value = SimpleNamespace(name="job-1")

    client = AzureMLBatchClient(config)
    monkeypatch.setattr(client, "_blob", lambda: blob_service)
    monkeypatch.setattr(client, "_ml", lambda: ml_client)

    job_name = client.submit(question=question, word_count=word_count, answers=answers)

    upload_calls = [call.kwargs for call in container.upload_blob.call_args_list]
    invocation = ml_client.batch_endpoints.invoke.call_args.kwargs
    assignment_uri = invocation["inputs"]["assignment_json_file"].path
    return SimpleNamespace(
        job_name=job_name,
        uploads={call["name"]: call["data"] for call in upload_calls},
        upload_calls=upload_calls,
        refused=refused,
        invocation=invocation,
        folder=assignment_uri.split("/paths/", 1)[1].rsplit("/", 1)[0],
    )


def test_submit_uploads_the_assignment_json_and_answers_into_one_folder(monkeypatch):
    submitted = _submit(monkeypatch, _config())

    assert re.fullmatch(_INPUTS_FOLDER, submitted.folder)
    uploads = {name.removeprefix(f"{submitted.folder}/"): data for name, data in submitted.uploads.items()}
    assert json.loads(uploads.pop("assignment.json")) == {
        "essay_question": _QUESTION,
        "word_count": 300,
        "class_context_block": "",
    }
    assert uploads == {
        "submissions/000000.txt": b"first answer",
        "submissions/000001.txt": b"second answer",
    }


def test_submit_invokes_the_endpoint_with_every_required_input(monkeypatch):
    # Non-default endpoint and asset versions, so they are seen to come from
    # the config. The data assets are pinned on every invoke because AzureML
    # disallows defaults on pipeline data inputs.
    config = _config(
        endpoint_name="custom-endpoint",
        pipeline_config_asset="azureml:pipeline_config_yaml:9",
        detection_pool_asset="azureml:detection_pool:2",
    )

    submitted = _submit(monkeypatch, config)

    assert submitted.job_name == "job-1"
    # The two run inputs point at the paths the answers and assignment were
    # uploaded to, through the datastore the workspace can authenticate to.
    uploaded_to = f"azureml://datastores/workspaceblobstore/paths/{submitted.folder}"
    assert submitted.invocation == {
        "endpoint_name": "custom-endpoint",
        # Unset, so the SDK sends no deployment header and the endpoint routes
        # to its default deployment.
        "deployment_name": None,
        "inputs": {
            "student_assignments_dir": SimpleNamespace(type="uri_folder", path=f"{uploaded_to}/submissions"),
            "assignment_json_file": SimpleNamespace(type="uri_file", path=f"{uploaded_to}/assignment.json"),
            "pipeline_config_file": SimpleNamespace(type="uri_file", path="azureml:pipeline_config_yaml:9"),
            "detection_pool": SimpleNamespace(type="uri_folder", path="azureml:detection_pool:2"),
        },
    }


def test_submit_invokes_the_configured_deployment(monkeypatch):
    submitted = _submit(monkeypatch, _config(deployment_name="pipeline-v2"))

    assert submitted.invocation["deployment_name"] == "pipeline-v2"


def test_submit_sends_the_same_inputs_to_the_same_folder(monkeypatch):
    # The folder is what the endpoint sees, so it must not depend on anything
    # but the inputs, such as the run or the order the answers are listed in.
    first = _submit(monkeypatch, _config())
    second = _submit(monkeypatch, _config(), answers=dict(reversed(_ANSWERS.items())))

    assert second.folder == first.folder


@pytest.mark.parametrize(
    "change",
    [
        {"question": "Is it better to be a generalist or a specialist?"},
        {"word_count": 500},
        {"answers": {**_ANSWERS, "000001.txt": "second answer, revised"}},
        # The same texts in the other order are different submissions.
        {"answers": {"000000.txt": "second answer", "000001.txt": "first answer"}},
        {"answers": {"000000.txt": "first answer"}},
    ],
    ids=["question", "word-count", "answer-text", "answer-order", "answer-dropped"],
)
def test_submit_sends_different_inputs_to_a_different_folder(monkeypatch, change):
    # A folder always holds the same content, so a job can never be pointed at
    # files that differ from what it was sent.
    assert _submit(monkeypatch, _config(), **change).folder != _submit(monkeypatch, _config()).folder


def test_submit_sends_the_same_inputs_to_another_folder_under_another_reuse_key(monkeypatch):
    # So a run can have every step run afresh, while runs keeping the old key
    # still reuse what they ran before.
    default = _submit(monkeypatch, _config())
    keyed = _submit(monkeypatch, _config(reuse_key="rerun-1"))

    assert re.fullmatch(_INPUTS_FOLDER, keyed.folder)
    assert keyed.folder != default.folder
    assert _submit(monkeypatch, _config(reuse_key="rerun-1")).folder == keyed.folder
    # The key names the folder only; the endpoint is sent the same files.
    assert {name.removeprefix(keyed.folder): data for name, data in keyed.uploads.items()} == {
        name.removeprefix(default.folder): data for name, data in default.uploads.items()
    }


def test_submit_uploads_only_what_is_not_there_yet_and_never_overwrites(monkeypatch):
    # As a run interrupted partway through uploading would have left it.
    submitted = _submit(monkeypatch, _config(), existing=["submissions/000000.txt", "assignment.json"])

    assert list(submitted.uploads) == [f"{submitted.folder}/submissions/000001.txt"]
    assert all(call["overwrite"] is False for call in submitted.upload_calls)


def test_submit_uploads_nothing_when_every_input_is_there(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    existing = ["assignment.json", *(f"submissions/{name}" for name in _ANSWERS)]

    submitted = _submit(monkeypatch, _config(), existing=existing)

    assert submitted.uploads == {}
    assert submitted.invocation["inputs"]["student_assignments_dir"].path.endswith(f"{submitted.folder}/submissions")
    assert f"All 3 input file(s) were already uploaded to {submitted.folder}" in caplog.text


def test_submit_accepts_a_file_a_concurrent_run_uploaded_first(monkeypatch, caplog):
    # Another run uploads the assignment after this one lists the folder, so this
    # run's own upload of it is refused. Both runs upload the same content, so
    # whichever lands first will do.
    caplog.set_level(logging.INFO)
    submitted = _submit(monkeypatch, _config(), refused_paths={"assignment.json"})

    # Only what this run wrote itself is counted as uploaded.
    assert f"Uploaded 2 of 3 input file(s) to {submitted.folder}" in caplog.text

    assignment = f"{submitted.folder}/assignment.json"
    assert submitted.refused == [assignment]
    # The other files are still uploaded, and the job is still sent, reading the
    # assignment the other run uploaded.
    assert sorted(submitted.uploads) == [
        assignment,
        f"{submitted.folder}/submissions/000000.txt",
        f"{submitted.folder}/submissions/000001.txt",
    ]
    assert submitted.invocation["inputs"]["assignment_json_file"].path.endswith(assignment)


@pytest.mark.parametrize(
    "refusal",
    [
        # The SDK raises ResourceExistsError for these conflicts too.
        ("ResourceExistsError", 409, "ContainerBeingDeleted"),
        ("ResourceExistsError", 409, "ResourceTypeMismatch"),
        ("ResourceExistsError", 409, "ResourceAlreadyExists"),
        # As when the VPN route to the private endpoint drops.
        ("HttpResponseError", 403, "AuthorizationFailure"),
    ],
)
def test_submit_raises_on_any_other_upload_failure(monkeypatch, refusal):
    # None of these leave the blob written, so a job sent anyway would fail
    # later for want of its input.
    ml_client = MagicMock()
    error_name, _, error_code = refusal

    with pytest.raises(Exception, match=error_code) as raised:
        _submit(monkeypatch, _config(), refused_paths={"assignment.json"}, refusal=refusal, ml_client=ml_client)

    assert type(raised.value) is getattr(sys.modules["azure.core.exceptions"], error_name)
    ml_client.batch_endpoints.invoke.assert_not_called()


@pytest.mark.parametrize(
    ("error_name", "status_code", "transient"),
    [
        ("ServiceRequestError", None, True),
        ("ServiceResponseError", None, True),
        ("HttpResponseError", 503, True),
        ("HttpResponseError", 429, True),
        ("HttpResponseError", 404, False),
        ("HttpResponseError", None, False),
    ],
)
def test_job_status_marks_only_retryable_sdk_errors_as_transient(monkeypatch, error_name, status_code, transient):
    exceptions = _stub_azure_core_exceptions(monkeypatch)
    error_cls = getattr(exceptions, error_name)
    error = error_cls("boom", status_code=status_code) if status_code is not None else error_cls("boom")

    ml_client = MagicMock()
    ml_client.jobs.get.side_effect = error
    client = AzureMLBatchClient(_config())
    monkeypatch.setattr(client, "_ml", lambda: ml_client)

    with pytest.raises(TransientEndpointError if transient else error_cls):
        client.job_status("job-1")


def test_job_status_returns_the_sdk_enum_value(monkeypatch):
    _stub_azure_core_exceptions(monkeypatch)

    # Mirrors the SDK's ``JobStatus``, whose ``str()`` is ``"JobStatus.COMPLETED"``.
    class JobStatus(str, Enum):
        COMPLETED = "Completed"

    ml_client = MagicMock()
    ml_client.jobs.get.return_value = SimpleNamespace(status=JobStatus.COMPLETED)
    client = AzureMLBatchClient(_config())
    monkeypatch.setattr(client, "_ml", lambda: ml_client)

    status = client.job_status("job-1")

    # The enum member itself would pass an ``==`` check, so check the type too.
    assert status == "Completed"
    assert type(status) is str


def test_cancel_requests_cancellation_of_the_named_job(monkeypatch):
    ml_client = MagicMock()
    client = AzureMLBatchClient(_config())
    monkeypatch.setattr(client, "_ml", lambda: ml_client)

    client.cancel("job-1")

    ml_client.jobs.begin_cancel.assert_called_once_with("job-1")


def test_sdk_clients_share_one_credential_with_the_full_default_chain(monkeypatch):
    sdk_classes = {
        ("azure.identity", "DefaultAzureCredential"): MagicMock(),
        ("azure.ai.ml", "MLClient"): MagicMock(),
        ("azure.storage.blob", "BlobServiceClient"): MagicMock(),
    }
    for (module_name, class_name), cls in sdk_classes.items():
        module = ModuleType(module_name)
        setattr(module, class_name, cls)
        monkeypatch.setitem(sys.modules, module_name, module)
    credential_cls, ml_client_cls, blob_service_cls = sdk_classes.values()

    client = AzureMLBatchClient(_config())
    client._ml()
    client._blob()

    # No exclusions: the environment credential is how a service principal
    # authenticates a headless run.
    credential_cls.assert_called_once_with()
    credential = credential_cls.return_value
    assert ml_client_cls.call_args.args[0] is credential
    assert blob_service_cls.call_args.kwargs["credential"] is credential


# ---------------------------------------------------------------------------
# Downloaded output parsing
# ---------------------------------------------------------------------------


def _write_report(folder, submission_id, payload=None):
    """Write one submission's report and verdict record, as the pipeline names them."""
    folder.mkdir(parents=True, exist_ok=True)
    record = json.dumps(_record(submission_id, "No action")) if payload is None else payload
    (folder / f"{submission_id}.json").write_text(record, encoding="utf-8")
    (folder / f"{submission_id}.md").write_text("# report", encoding="utf-8")


def test_parse_analysis_reports_reads_the_record_beside_each_report(tmp_path):
    _write_report(tmp_path, "000000.txt")
    # The batch sidecar has no report beside it, so it is not read as a verdict.
    (tmp_path / "batch_verdict.json").write_text(json.dumps({"alpha": 0.05, "docs": []}), encoding="utf-8")

    records = parse_analysis_reports(tmp_path)

    assert list(records) == ["000000.txt"]
    assert records["000000.txt"]["decision"] == "No action"


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"submission_id": "000000.txt", "score": 0.9, "tau": 0.7}),
        json.dumps({"decision": "Flag for review", "is_flagged": True, "score": 0.9, "tau": 0.7}),
    ],
    ids=["unreadable", "not-an-object", "no-decision", "no-submission-id"],
)
def test_parse_analysis_reports_skips_an_unusable_record_with_a_warning(tmp_path, caplog, payload):
    _write_report(tmp_path, "000000.txt", payload)

    records = parse_analysis_reports(tmp_path)

    assert records == {}
    assert "Skipping" in caplog.text
    # Already warned about as unusable, so not also reported as unused.
    assert len(caplog.records) == 1


def test_parse_analysis_reports_warns_about_json_files_it_did_not_read(tmp_path, caplog):
    _write_report(tmp_path, "000000.txt")
    (tmp_path / "batch_verdict.json").write_text("{}", encoding="utf-8")
    (tmp_path / "nested" / "orphan.txt.json").parent.mkdir()
    (tmp_path / "nested" / "orphan.txt.json").write_text("{}", encoding="utf-8")

    records = parse_analysis_reports(tmp_path)

    assert list(records) == ["000000.txt"]
    assert len(caplog.records) == 1
    warning = caplog.records[0]
    assert warning.levelname == "WARNING"
    assert "batch_verdict.json" in warning.getMessage()
    assert str(Path("nested") / "orphan.txt.json") in warning.getMessage()
    assert "000000.txt.json" not in warning.getMessage()


def _download(monkeypatch, write_outputs, **config_overrides):
    """Run :meth:`AzureMLBatchClient.download_results` against a stub ``jobs.download``.

    *write_outputs* is called with the download folder, standing in for the SDK
    writing the job's output into it.

    Returns:
        The parsed records and the stub ML client.
    """
    ml_client = MagicMock()
    ml_client.jobs.download.side_effect = lambda **kwargs: write_outputs(Path(kwargs["download_path"]))
    client = AzureMLBatchClient(_config(**config_overrides))
    monkeypatch.setattr(client, "_ml", lambda: ml_client)

    return client.download_results("job-1"), ml_client


def test_download_results_reads_the_analysis_reports_output(monkeypatch):
    def write_outputs(root):
        _write_report(root / "named-outputs" / "analysis_reports", "000000.txt")
        # Not the analysis_reports output, so not read.
        _write_report(root / "named-outputs" / "other_output", "000001.txt")

    records, ml_client = _download(monkeypatch, write_outputs)

    assert list(records) == ["000000.txt"]
    ml_client.jobs.download.assert_called_once()
    assert ml_client.jobs.download.call_args.kwargs["name"] == "job-1"
    assert ml_client.jobs.download.call_args.kwargs["output_name"] == "analysis_reports"


def test_download_results_falls_back_to_the_download_folder(monkeypatch):
    records, _ = _download(monkeypatch, lambda root: _write_report(root, "000000.txt"))

    assert list(records) == ["000000.txt"]


def test_download_results_raises_when_nothing_was_downloaded(monkeypatch):
    # As the SDK does for an output it cannot resolve: no error, no files.
    with pytest.raises(RuntimeError, match="Nothing was downloaded .* job-1"):
        _download(monkeypatch, lambda root: None)


def test_download_results_discards_the_download_by_default(monkeypatch):
    download_paths = []

    def write_outputs(root):
        download_paths.append(root)
        _write_report(root, "000000.txt")

    _download(monkeypatch, write_outputs)

    assert not download_paths[0].exists()


def test_download_results_keeps_the_download_in_the_reports_dir(monkeypatch, tmp_path):
    def write_outputs(root):
        _write_report(root / "named-outputs" / "analysis_reports", "000000.txt")

    records, _ = _download(monkeypatch, write_outputs, reports_dir=tmp_path / "reports")

    assert list(records) == ["000000.txt"]
    kept = tmp_path / "reports" / "job-1" / "named-outputs" / "analysis_reports"
    assert sorted(path.name for path in kept.iterdir()) == ["000000.txt.json", "000000.txt.md"]
