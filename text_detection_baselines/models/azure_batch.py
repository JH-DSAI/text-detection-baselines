"""Detector backed by the HopDetect Azure ML batch inference endpoint.

Unlike the other detectors in this package, this one runs remotely and
asynchronously: a single :meth:`AzureBatchDetector.predict` call uploads the
answers to blob storage, invokes the batch endpoint, polls until the job
finishes, and downloads the per-submission verdicts. A call therefore takes
minutes, not milliseconds, and needs Azure credentials.

The wire contract is the one the HopDetect backend consumes (dsai_detection
at ``1c87c29``, ``SubmissionResult`` schema 1.2):

* Submissions are uploaded as individual files; the pipeline's ``doc_id`` is the
  **full filename including its extension**, which is how results are matched
  back to input rows here.
* The job's ``analysis_reports`` output holds ``<doc_id>.json`` (the structured
  verdict -- the ``SubmissionResult`` record minus ``report_markdown``, plus an
  explicit ``is_flagged`` boolean).
* ``decision`` is one of ``Flag for review``, ``No action``, or ``Inconclusive``.

Mapping onto :class:`~.base.ModelOutput`:

* ``predictions`` -- the record's ``is_flagged``.
* ``ood_flags`` -- an ``Inconclusive`` decision, i.e. a submission the detector
  declined to assess (unreadable, too short, extraction quality too low).
* ``scores`` -- ``score - tau``. The raw ``score`` is a window-max cosine judged
  against ``tau``, a *per-document* length-matched conformal threshold, so raw
  scores are not comparable across submissions and ranking metrics computed on
  them would be meaningless. The margin is the comparable quantity, and it is
  unbounded, hence ``normalized_scores=False``.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import PositiveFloat, PositiveInt, ValidationError
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..settings import ENV_PREFIX
from .base import ModelOutput, ModelUnavailableError, TextDetector
from .cache import ScoreCache

LOGGER = logging.getLogger(__name__)

#: Decision strings emitted by the scoring step (dsai_detection
#: ``deploy/score.py`` ``DECISION_MAPPING`` at ``1c87c29``).
FLAG_DECISION = "Flag for review"
NO_ACTION_DECISION = "No action"
INCONCLUSIVE_DECISION = "Inconclusive"

#: Azure ML job states mapped to the three outcomes this detector cares about.
#: Mirrors text-detect-batch ``backend/app/services/azure_batch.py``
#:``_STATUS_MAP`` at ``9829695``.
#: Anything unrecognized is treated as still pending rather than as a failure.
_TERMINAL_SUCCESS = frozenset({"Completed"})
_TERMINAL_FAILURE = frozenset({"Failed", "Canceled", "CancelRequested"})

#: HTTP statuses worth polling through: timeouts, throttling, and server-side errors.
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

#: Name of the batch job output holding the per-submission reports.
ANALYSIS_REPORTS_OUTPUT = "analysis_reports"

#: The SDK modules :class:`AzureMLBatchClient` imports, from the ``azure`` extra.
_AZURE_SDK_MODULES = ("azure.ai.ml", "azure.identity", "azure.storage.blob")

#: Namespace of this detector's entries in the score cache.
_SCORE_CACHE_NAMESPACE = "azure-batch/verdicts"

#: Part of every cache key. Bump it when a change to what a job is sent would
#: change its verdicts; the endpoint, its deployment and data assets, and the
#: question and answers are already keyed.
_SCORE_CACHE_VERSION = 1


class MissingConfigurationError(ModelUnavailableError):
    """Raised when the ``TDB_AZURE_BATCH_*`` settings are unset or unusable."""


class MissingDependencyError(ModelUnavailableError):
    """Raised when the Azure SDKs the real client needs are not installed."""


class TransientEndpointError(RuntimeError):
    """Raised by a :class:`BatchEndpointClient` for a failure that may clear up on retry."""


#: Prefix of the environment variables :class:`AzureBatchConfig` reads.
AZURE_BATCH_ENV_PREFIX = f"{ENV_PREFIX}AZURE_BATCH_"


class AzureBatchConfig(BaseSettings):
    """Settings for the Azure ML batch endpoint and the jobs submitted to it."""

    # ``frozen`` because the detector holds one config for the life of a run.
    # ``env_ignore_empty`` so an exported-but-blank variable reads as unset and
    # reports as missing, rather than reaching Azure as an empty account URL.
    # ``match_prefix`` so a ``TDB_AZURE_BATCH_*`` key in ``.env`` that matches no
    # field -- usually a typo -- is rejected rather than silently leaving that
    # field at its default, while the file's other keys are left to the models
    # that declare them.
    model_config = SettingsConfigDict(
        env_prefix=AZURE_BATCH_ENV_PREFIX,
        env_file=".env",
        env_ignore_empty=True,
        dotenv_filtering="match_prefix",
        frozen=True,
    )

    storage_account_url: str
    storage_container: str
    datastore_name: str
    ml_subscription_id: str
    ml_resource_group: str
    ml_workspace_name: str
    endpoint_name: str = "text-detection-batch-proc-test"
    # Unset invokes the endpoint's default deployment.
    deployment_name: str | None = None
    # Required pinned Data Assets for the detection pipeline (AzureML disallows
    # defaults on data inputs, so these are attached explicitly on every invoke).
    pipeline_config_asset: str = "azureml:pipeline_config_yaml:9"
    detection_pool_asset: str = "azureml:detection_pool:5"
    # Fallback word count for the assignment JSON.
    assignment_default_word_count: PositiveInt = 300
    # Blob prefix this package writes under, kept separate from the
    # application's ``class-<id>/assignment-<id>`` tree.
    blob_prefix: str = "text-detection-baselines"
    # How often a submitted job is polled, and how long to wait for it before
    # cancelling it.
    poll_interval_seconds: PositiveFloat = 30.0
    timeout_seconds: PositiveFloat = 10800.0
    # Split a question's answers across jobs of at most this many. Unset sends
    # them all in one job, which is the regime the endpoint's batch-level
    # calibration assumes.
    max_batch_size: PositiveInt | None = None
    # Keep each job's downloaded ``analysis_reports`` output, for debugging, in
    # a folder named for the job under this one. Unset, it is downloaded to a
    # temporary folder and discarded once parsed.
    reports_dir: Path | None = None

    @classmethod
    def from_env(cls) -> AzureBatchConfig:
        """Build a config from environment variables and ``.env``.

        Returns:
            A populated :class:`AzureBatchConfig`.

        Raises:
            MissingConfigurationError: If a required variable is unset, any
                variable holds a value the field rejects, or ``.env`` holds a
                ``TDB_AZURE_BATCH_*`` key that matches no field. An endpoint
                cannot be reached without them, so the whole environment is
                validated up front and every problem reported together, rather
                than one surfacing at a time as an Azure SDK error.
        """
        try:
            return cls()
        except ValidationError as exc:
            problems = ", ".join(f"{_error_variable(error)} ({error['msg'].lower()})" for error in exc.errors())
            raise MissingConfigurationError(
                f"Azure batch endpoint is not configured. Check: {problems}",
            ) from exc


def _error_variable(error: ErrorDetails) -> str:
    """Name the environment variable one validation error came from."""
    field = ".".join(str(part) for part in error["loc"]).upper()
    return f"{AZURE_BATCH_ENV_PREFIX}{field}" if field else "environment"


class BatchEndpointClient(Protocol):
    """The remote operations :class:`AzureBatchDetector` needs.

    Extracted as a protocol so the detector can be tested without Azure
    credentials or network access.
    """

    def submit(self, *, run_prefix: str, question: str, word_count: int, answers: dict[str, str]) -> str:
        """Upload one assignment's answers and invoke the endpoint.

        Args:
            run_prefix:  Blob path prefix unique to this invocation.
            question:    The assignment prompt.
            word_count:  Expected answer length, for the assignment JSON.
            answers:     Submission filename to answer text.

        Returns:
            The Azure ML job name, for polling.
        """
        ...

    def job_status(self, job_name: str) -> str:
        """Return the raw Azure ML job status string.

        Raises:
            TransientEndpointError: If the status could not be fetched for a
                reason that may clear up on its own, such as a dropped
                connection.
        """
        ...

    def cancel(self, job_name: str) -> None:
        """Ask Azure ML to cancel the job, without waiting for it to stop."""
        ...

    def download_results(self, job_name: str) -> dict[str, dict[str, Any]]:
        """Return the finished job's verdict records, keyed by submission id."""
        ...

    def delete_inputs(self, run_prefix: str) -> None:
        """Delete whatever :meth:`submit` uploaded under *run_prefix*, if anything."""
        ...


class AzureMLBatchClient:
    """:class:`BatchEndpointClient` backed by the real Azure ML SDK."""

    def __init__(self, config: AzureBatchConfig) -> None:
        self.config = config
        self._azure_credential: Any | None = None
        self._ml_client: Any | None = None
        self._blob_service: Any | None = None

    # -- lazily constructed SDK handles ------------------------------------
    # The Azure SDKs are an optional dependency and cost seconds to import, so
    # they are imported on first use rather than at module scope: importing
    # ``models`` must not require them.

    def _ml(self) -> Any:
        if self._ml_client is None:
            from azure.ai.ml import MLClient

            self._ml_client = MLClient(
                self._credential(),
                subscription_id=self.config.ml_subscription_id,
                resource_group_name=self.config.ml_resource_group,
                workspace_name=self.config.ml_workspace_name,
            )
        return self._ml_client

    def _blob(self) -> Any:
        if self._blob_service is None:
            from azure.storage.blob import BlobServiceClient

            self._blob_service = BlobServiceClient(
                account_url=self.config.storage_account_url,
                credential=self._credential(),
            )
        return self._blob_service

    def _credential(self) -> Any:
        # One credential for both clients, so the chain is walked and a token
        # fetched once rather than per client.
        if self._azure_credential is None:
            from azure.identity import DefaultAzureCredential

            self._azure_credential = DefaultAzureCredential()
        return self._azure_credential

    def _input_uri(self, blob_path: str) -> str:
        # A datastore URI rather than a raw blob URL: the pipeline runs inside
        # the Azure ML workspace, which cannot authenticate against the blob
        # API directly.
        return f"azureml://datastores/{self.config.datastore_name}/paths/{blob_path}"

    # -- BatchEndpointClient ------------------------------------------------

    def submit(self, *, run_prefix: str, question: str, word_count: int, answers: dict[str, str]) -> str:
        """Upload the assignment and its answers, then invoke the endpoint."""
        from azure.ai.ml import Input

        container = self._blob().get_container_client(self.config.storage_container)

        submissions_prefix = f"{run_prefix}/submissions"
        for filename, text in answers.items():
            container.upload_blob(
                name=f"{submissions_prefix}/{filename}",
                data=text.encode("utf-8"),
                overwrite=True,
            )

        assignment_path = f"{run_prefix}/assignment.json"
        assignment = {
            "essay_question": question,
            "word_count": word_count,
            "class_context_block": "",
        }
        container.upload_blob(
            name=assignment_path,
            data=json.dumps(assignment).encode("utf-8"),
            overwrite=True,
        )

        job = self._ml().batch_endpoints.invoke(
            endpoint_name=self.config.endpoint_name,
            deployment_name=self.config.deployment_name,
            inputs={
                "student_assignments_dir": Input(type="uri_folder", path=self._input_uri(submissions_prefix)),
                "assignment_json_file": Input(type="uri_file", path=self._input_uri(assignment_path)),
                "pipeline_config_file": Input(type="uri_file", path=self.config.pipeline_config_asset),
                "detection_pool": Input(type="uri_folder", path=self.config.detection_pool_asset),
            },
        )
        return str(job.name)

    def job_status(self, job_name: str) -> str:
        """Return the raw Azure ML job status string."""
        from azure.core.exceptions import HttpResponseError, ServiceRequestError, ServiceResponseError

        # The SDK retries each request itself, but only for a few seconds. These
        # are the failures left once it gives up.
        try:
            status = self._ml().jobs.get(job_name).status
        except (ServiceRequestError, ServiceResponseError) as exc:
            raise TransientEndpointError(str(exc)) from exc
        except HttpResponseError as exc:
            if exc.status_code in _RETRYABLE_HTTP_STATUSES:
                raise TransientEndpointError(str(exc)) from exc
            raise

        # The SDK reports a ``(str, Enum)`` member, which compares equal to
        # ``"Completed"`` but whose ``str()`` is ``"JobStatus.COMPLETED"``.
        return status.value if isinstance(status, Enum) else str(status)

    def cancel(self, job_name: str) -> None:
        """Request cancellation. The returned poller is not waited on."""
        self._ml().jobs.begin_cancel(job_name)

    def download_results(self, job_name: str) -> dict[str, dict[str, Any]]:
        """Download ``analysis_reports`` and parse the per-submission verdicts.

        The download is kept under :attr:`AzureBatchConfig.reports_dir` when
        that is set, and otherwise made to a temporary folder.
        """
        import tempfile

        if self.config.reports_dir is None:
            with tempfile.TemporaryDirectory() as tmpdir:
                return self._download_and_parse(job_name, Path(tmpdir))

        download_dir = self.config.reports_dir / job_name
        # Logged before the download, so the folder can be found even if
        # parsing what landed in it fails.
        LOGGER.info("Saving the reports of batch job %s to %s", job_name, download_dir)
        download_dir.mkdir(parents=True, exist_ok=True)
        return self._download_and_parse(job_name, download_dir)

    def _download_and_parse(self, job_name: str, download_dir: Path) -> dict[str, dict[str, Any]]:
        self._ml().jobs.download(
            name=job_name,
            download_path=download_dir,
            output_name=ANALYSIS_REPORTS_OUTPUT,
        )

        # The SDK skips an output it cannot resolve with only a debug log,
        # which would otherwise surface as every verdict going missing.
        if not any(path.is_file() for path in download_dir.rglob("*")):
            raise RuntimeError(
                f"Nothing was downloaded for the {ANALYSIS_REPORTS_OUTPUT!r} output of batch job {job_name}",
            )

        # The SDK writes a named output under ``named-outputs/``, except for
        # a batch job that is not a pipeline job, whose scoring output it
        # writes straight into the download folder.
        output_dir = download_dir / "named-outputs" / ANALYSIS_REPORTS_OUTPUT
        if not output_dir.exists():
            output_dir = download_dir

        return parse_analysis_reports(output_dir)

    def delete_inputs(self, run_prefix: str) -> None:
        """Delete every blob under the run's prefix, one request each.

        Listed rather than taken from what :meth:`submit` meant to upload, so a
        submission that failed partway is cleaned up too.
        """
        container = self._blob().get_container_client(self.config.storage_container)
        # Batch delete isn't supported on all storage accounts, according to
        # Claude, so we delete one-by-one
        for blob in container.list_blobs(name_starts_with=f"{run_prefix}/"):
            container.delete_blob(blob.name)


def parse_analysis_reports(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Read ``<doc_id>.json`` verdict records from a downloaded output folder.

    Each record's ``submission_id`` is its input (submission) filename, used as
    its key in the returned dictionary. A JSON file with no report beside it is
    not read, and is named in a warning.

    Args:
        output_dir: Directory holding the job's ``analysis_reports`` output.

    Returns:
        Verdict records keyed by submission id (input filename).
    """
    records: dict[str, dict[str, Any]] = {}
    read_files: set[Path] = set()

    # Iterate over reports to find JSON verdicts, as the HopDetect backend does
    for md_file in sorted(output_dir.rglob("*.md")):
        json_file = md_file.with_suffix(".json")
        if json_file.exists():
            read_files.add(json_file)
            try:
                record = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                LOGGER.warning("Skipping unreadable verdict file %s", json_file)
                continue

            if not isinstance(record, dict) or "decision" not in record or "submission_id" not in record:
                LOGGER.warning("Skipping malformatted verdict file %s", json_file)
                continue

            submission_id = record["submission_id"]
            records[str(submission_id)] = record

    unused = sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*.json") if path not in read_files)
    if unused:
        LOGGER.warning(
            "Ignoring %d JSON file(s) with no report beside them in %s: %s",
            len(unused),
            output_dir,
            _some(unused),
        )

    return records


def _some(names: list[str], limit: int = 5) -> str:
    """List the first *limit* names, and how many more there are."""
    shown = ", ".join(names[:limit])
    return f"{shown} (and {len(names) - limit} more)" if len(names) > limit else shown


def _is_ood(record: dict[str, Any]) -> bool:
    """Whether a verdict record marks its submission out of distribution."""
    return record.get("decision") == INCONCLUSIVE_DECISION or record.get("inconclusive_reason") is not None


def _is_usable(record: dict[str, Any]) -> bool:
    """Whether a verdict record can be mapped onto :class:`~.base.ModelOutput`.

    A submission flagged OOD may lack a ``score`` and ``tau``, since its margin
    is skipped by the ranking metrics. Any other submission must have both.
    """
    return _is_ood(record) or (record.get("score") is not None and record.get("tau") is not None)


def _missing_azure_sdks() -> list[str]:
    """Name the SDK modules that cannot be imported, without importing them."""
    missing = []
    for name in _AZURE_SDK_MODULES:
        try:
            spec = find_spec(name)
        except ModuleNotFoundError:  # a parent package, such as ``azure`` itself
            spec = None
        if spec is None:
            missing.append(name)
    return missing


class AzureBatchDetector(TextDetector):
    """Detector that scores submissions via the Azure ML batch endpoint.

    One :meth:`predict` call is one endpoint invocation (or one per chunk, when
    :attr:`AzureBatchConfig.max_batch_size` is set): the pipeline builds a support set from the
    assignment question and calibrates thresholds across the answers it is
    given, so the composition of the batch is part of the input, not an
    implementation detail.

    Each job's verdict records are stored in :attr:`score_cache`, when it is set.
    Records are stored as soon as the job finishes, keyed by the endpoint, its deployment and data
    assets, the question, and the answers exactly as submitted. A rerun then
    submits only the jobs that have not finished before. The records are mapped
    onto :class:`~.base.ModelOutput` fresh on every call. Nothing is cached
    unless :attr:`AzureBatchConfig.deployment_name` is set, because the
    endpoint's default deployment can change from one run to the next.
    """

    requires_question = True

    def __init__(
        self,
        model_name: str,
        normalized_scores: bool,
        ood_margin: float,
        seed: int,
        config: AzureBatchConfig | None = None,
        client: BatchEndpointClient | None = None,
    ) -> None:
        """Initialize the detector.

        Args:
            model_name:       Registry name, reported in results.
            normalized_scores: Must be False; the score margin is unbounded.
            ood_margin:       Unused. OOD comes from the endpoint's own
                ``Inconclusive`` decision, not from a score-confidence band.
            seed:             Unused. Scoring happens remotely.
            config:           Connection settings. Read from the environment on
                first use when omitted.
            client:           Remote-operations implementation. A real
                :class:`AzureMLBatchClient` is built on first use when omitted.
        """
        super().__init__(model_name, normalized_scores, ood_margin, seed)
        self._config = config
        self._client = client
        self._warned_uncached = False

    @property
    def config(self) -> AzureBatchConfig:
        """The connection settings, read from the environment on first access."""
        if self._config is None:
            self._config = AzureBatchConfig.from_env()
        return self._config

    def _ensure_client(self) -> BatchEndpointClient:
        if self._client is None:
            # Checked here rather than left to the client's lazy imports, which
            # would fail as a bare ModuleNotFoundError partway through a run.
            missing = _missing_azure_sdks()
            if missing:
                raise MissingDependencyError(
                    f"Azure SDKs are not installed (missing {', '.join(missing)}). "
                    "Run in the pixi azure environment (pixi run -e azure main ...), "
                    "or install the extra if using pip (pip install 'text-detection-baselines[azure]').",
                )
            self._client = AzureMLBatchClient(self.config)
        return self._client

    def check_available(self) -> None:
        """Check that the Azure SDKs are installed and the settings are usable.

        Both checks are local. Credentials and the endpoint are first tried by
        :meth:`predict`.

        Raises:
            MissingDependencyError: If no client was given and the Azure SDKs
                are not installed.
            MissingConfigurationError: If no config was given and the
                ``TDB_AZURE_BATCH_*`` settings are unset or unusable.
        """
        self._ensure_client()
        _ = self.config

    def predict(self, question: str, answers: list[str]) -> ModelOutput:
        """Score one assignment's answers on the batch endpoint.

        Args:
            question: The assignment prompt. Required: the pipeline generates
                its per-assignment support set from it.
            answers:  The submissions to score.

        Returns:
            Output arrays parallel to *answers*.

        Raises:
            ValueError: If *question* is empty.
            MissingDependencyError: If no client was given and the Azure SDKs
                are not installed.
            MissingConfigurationError: If no config was given and the
                ``TDB_AZURE_BATCH_*`` settings are unset or unusable.
        """
        if not question.strip():
            raise ValueError(
                f"Model '{self.model_name}' requires an assignment question, but was given an empty one.",
            )

        if not answers:
            return ModelOutput(
                scores=np.empty(0, dtype=float),
                predictions=np.empty(0, dtype=int),
                ood_flags=np.empty(0, dtype=bool),
            )

        # Before the config is read, so a missing install is reported ahead of
        # missing settings.
        client = self._ensure_client()
        chunk_size = self.config.max_batch_size or len(answers)
        records: dict[str, dict[str, Any]] = {}
        for start in range(0, len(answers), chunk_size):
            chunk = answers[start : start + chunk_size]
            records.update(self._score_chunk(client, question, chunk, first_index=start))

        return self._to_output(records, n_answers=len(answers))

    def _score_chunk(
        self, client: BatchEndpointClient, question: str, answers: list[str], first_index: int
    ) -> dict[str, dict[str, Any]]:
        """Run one endpoint invocation, unless it is cached, and return its verdict records."""
        submissions = {self._submission_filename(first_index + offset): text for offset, text in enumerate(answers)}

        cache = self._verdict_cache()
        cache_key = self._verdict_cache_key(question, submissions)
        if cache is not None:
            cached = cache.get(_SCORE_CACHE_NAMESPACE, cache_key)
            if cached is not None:
                LOGGER.info("Read the verdicts for %d answer(s) from the score cache", len(submissions))
                return cached

        # Globally unique per invocation: concurrent evaluation runs share the
        # container, and a reused prefix would have one run's job read another
        # run's submissions folder.
        run_prefix = f"{self.config.blob_prefix}/{uuid.uuid4()}"

        LOGGER.info("Submitting %d answer(s) to endpoint %s", len(submissions), self.config.endpoint_name)
        try:
            job_name = client.submit(
                run_prefix=run_prefix,
                question=question,
                word_count=self.config.assignment_default_word_count,
                answers=submissions,
            )
            LOGGER.info("Batch job %s submitted; polling every %.0fs", job_name, self.config.poll_interval_seconds)

            self._wait_for_job(client, job_name)
            records = client.download_results(job_name)
        finally:
            # The answers are dataset text, which should not outlive the job,
            # whether it finished or was abandoned.
            self._delete_inputs(client, run_prefix)

        # Only this job's answers: :meth:`predict` merges the chunks, so a stray
        # record under another chunk's filename would replace that answer's own
        # verdict.
        verdicts = {name: records[name] for name in submissions if name in records}

        # Only a complete set that :meth:`_to_output` can map, so that a job some
        # of whose verdicts went missing or are unusable is submitted again on the
        # next run rather than failing from the cache.
        if cache is not None and len(verdicts) == len(submissions) and all(map(_is_usable, verdicts.values())):
            cache.put(_SCORE_CACHE_NAMESPACE, cache_key, verdicts)
        return verdicts

    def _verdict_cache(self) -> ScoreCache | None:
        """Return :attr:`score_cache`, or None if the verdicts cannot be tied to one deployment."""
        if self.score_cache is None:
            return None
        if self.config.deployment_name is None:
            if not self._warned_uncached:
                LOGGER.warning(
                    "Not caching verdicts: %sDEPLOYMENT_NAME is unset, and the endpoint's default "
                    "deployment may change between runs. Every run submits every job.",
                    AZURE_BATCH_ENV_PREFIX,
                )
                self._warned_uncached = True
            return None
        return self.score_cache

    def _verdict_cache_key(self, question: str, submissions: dict[str, str]) -> dict[str, Any]:
        """Everything that determines one job's verdicts: what runs it, and on what."""
        config = self.config
        return {
            "version": _SCORE_CACHE_VERSION,
            "ml_subscription_id": config.ml_subscription_id,
            "ml_resource_group": config.ml_resource_group,
            "ml_workspace_name": config.ml_workspace_name,
            "endpoint_name": config.endpoint_name,
            "deployment_name": config.deployment_name,
            "pipeline_config_asset": config.pipeline_config_asset,
            "detection_pool_asset": config.detection_pool_asset,
            "word_count": config.assignment_default_word_count,
            "question": question,
            "answers": submissions,
        }

    @staticmethod
    def _submission_filename(index: int) -> str:
        """Blob filename for one answer.

        Zero-padded so the endpoint's alphabetical file ordering matches dataset
        order, which makes the job's own logs readable next to these results.
        """
        return f"{index:06d}.txt"

    def _wait_for_job(self, client: BatchEndpointClient, job_name: str) -> None:
        """Block until the job succeeds, cancelling it if the wait is abandoned.

        Raises:
            RuntimeError: If the job reaches a failure state or does not finish
                within :attr:`AzureBatchConfig.timeout_seconds`.
        """
        try:
            status = self._poll_until_finished(client, job_name)
        except BaseException:
            # Timed out, interrupted, or lost track of the job: it may still be
            # running, and billing, with nothing left waiting for its results.
            self._cancel_job(client, job_name)
            raise

        if status in _TERMINAL_FAILURE:
            raise RuntimeError(f"Azure ML batch job {job_name} ended in state {status!r}")
        LOGGER.info("Batch job %s completed", job_name)

    def _poll_until_finished(self, client: BatchEndpointClient, job_name: str) -> str:
        """Return the job's terminal status, polling until it has one.

        Each change of state is logged. A state that persists is logged again
        after exponentially longer intervals, so a job stuck in a state such as
        ``NotResponding`` is visible without a line for every poll.

        A :class:`TransientEndpointError` is logged and polled through; any other
        error from the client ends the wait.

        Raises:
            RuntimeError: If the job does not finish within
                :attr:`AzureBatchConfig.timeout_seconds`.
        """
        config = self.config
        deadline = time.monotonic() + config.timeout_seconds
        status = None
        # When the job entered its current state, and how long after that to next log it.
        changed_at = remind_after = 0.0
        while True:
            previous = status
            try:
                status = client.job_status(job_name)
            except TransientEndpointError as exc:
                LOGGER.warning("Could not check batch job %s, will retry: %s", job_name, exc)
            else:
                if status in _TERMINAL_SUCCESS | _TERMINAL_FAILURE:
                    return status
                now = time.monotonic()
                if status != previous:
                    LOGGER.info("Batch job %s is %s", job_name, status)
                    changed_at, remind_after = now, config.poll_interval_seconds
                elif now - changed_at >= remind_after:
                    LOGGER.info("Batch job %s is still %s after %.0fs", job_name, status, now - changed_at)
                    remind_after = 2 * (now - changed_at)

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Azure ML batch job {job_name} did not finish within "
                    f"{config.timeout_seconds:.0f}s (last state {status!r})",
                )
            time.sleep(config.poll_interval_seconds)

    @staticmethod
    def _cancel_job(client: BatchEndpointClient, job_name: str) -> None:
        """Cancel an abandoned job, best effort.

        The job name is logged before the attempt, so it can be cancelled by hand
        if the attempt fails or is itself interrupted. A failure here is logged
        rather than raised, so it does not replace the error that abandoned the job.
        """
        LOGGER.warning("Cancelling batch job %s", job_name)
        try:
            client.cancel(job_name)
        except Exception as exc:
            LOGGER.warning("Could not cancel batch job %s, which may still be running: %s", job_name, exc)

    @staticmethod
    def _delete_inputs(client: BatchEndpointClient, run_prefix: str) -> None:
        """Delete a job's uploaded inputs, best effort.

        As with :meth:`_cancel_job`, a failure is logged, naming what was left
        behind, rather than raised over the run's own result or error.
        """
        try:
            client.delete_inputs(run_prefix)
        except Exception as exc:
            LOGGER.warning(
                "Could not delete uploaded inputs under %s, which remain in blob storage: %s", run_prefix, exc
            )

    def _to_output(self, records: dict[str, dict[str, Any]], n_answers: int) -> ModelOutput:
        """Map verdict records back onto dataset-order arrays.

        Raises:
            RuntimeError: If any submission has no verdict record. The pipeline
                emits one record per input file -- including files it declined
                to score -- so a gap means results and inputs cannot be aligned,
                and silently filling it would attribute one submission's verdict
                to another. Also if a submission not flagged OOD has no ``score``
                or ``tau``, since any stand-in margin would skew the ranking
                metrics.
        """
        scores = np.zeros(n_answers, dtype=float)
        predictions = np.zeros(n_answers, dtype=int)
        ood_flags = np.zeros(n_answers, dtype=bool)

        missing: list[str] = []
        unscored: list[str] = []
        for index in range(n_answers):
            key = self._submission_filename(index)
            record = records.get(key)
            if record is None:
                missing.append(key)
                continue

            decision = record.get("decision")
            # ``is_flagged`` is written precisely so the flag need not be
            # inferred from the decision string; the comparison is the fallback
            # for a record that predates it.
            flagged = record.get("is_flagged")
            predictions[index] = int(bool(flagged) if flagged is not None else decision == FLAG_DECISION)
            ood_flags[index] = _is_ood(record)
            if not _is_usable(record):
                unscored.append(key)
                continue

            score = record.get("score")
            tau = record.get("tau")
            # Otherwise left out by the pipeline for a submission it declined to
            # score. That row is flagged OOD, so the ranking metrics skip its 0.0
            # margin.
            if score is not None and tau is not None:
                scores[index] = float(score) - float(tau)

        if missing:
            raise RuntimeError(
                f"Endpoint returned no verdict for {len(missing)} of {n_answers} submission(s): {_some(missing)}",
            )
        if unscored:
            raise RuntimeError(
                f"Endpoint returned no score or tau for {len(unscored)} of {n_answers} submission(s) "
                f"not marked Inconclusive: {_some(unscored)}",
            )

        return ModelOutput(scores=scores, predictions=predictions, ood_flags=ood_flags)
