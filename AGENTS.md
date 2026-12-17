# AI Agent Instructions

These are the operational guidelines for any AI agent (e.g., Claude, Gemini, GPT) assisting with this repository.

## Core Directives

1. **Be Compact**: Deliver concise, direct code and responses. Avoid verbosity, redundant explanations, and overly conversational filler.
2. **Be Transparent**: Provide clear, self-explanatory code, and articulate reasoning for architectural decisions.
3. **Be Model Agnostic**: Keep what you write into the repository (docs, scripts, instructions) usable by any agent or person. Do not make it depend on the tools or quirks of a single LLM.

## Project Context

- **Project**: Text Detection Baselines
- **Description**: Command-line tool and library for running machine text detection benchmarks (prioritizing support for our model hosted in Azure)
- **Tech Stack**: Python 3.11+, PyTorch, NumPy, scikit-learn
- **Environment**: Run everything through `pixi`, e.g. `pixi run main`, `pixi run -e dev test`, `pixi run -e dev lint`. Installing the package with pip or uv is not yet supported.

## Reviewing and Posting

Begin anything you post to GitHub (PR reviews, PR and issue comments, PR descriptions) with this line:

```text
This text was generated using <model> by <provider> on behalf of <user>.
```

`<model>` is the model doing the work, `<provider>` is the company providing it, and `<user>` is the
requester's name from `git config user.name` (ask if it is unset). For example:

```text
This text was generated using Sonnet 5.5 by Anthropic on behalf of Ryan Hausen.
```

In a PR review, put the line once, at the top of the review summary, and post findings as inline
comments on the lines they concern.

## Testing the CLI

Avoid testing the details of CLI output formatting unless that formatting is essential to
correctness. The results table is rendered by `rich` and truncates headers at 80 columns, so
assertions on its contents are brittle.

Use `click.testing.CliRunner` (see the `runner` fixture in `tests/conftest.py`). It exercises the
real parameter parsing, param types, and exit codes, and a full evaluation run costs about 10ms.
Do not call a command's `.callback` directly: that bypasses everything click does, so the test
proves nothing about the command's wiring and has to hand-supply converted values and defaults.

Reach for `subprocess` only when the entry point itself or import-time state is what is under
test — module-as-script wiring, the `__main__` guard, or anything resolved when the dataset
registry is populated on import. `tests/test_cli_smoke.py` has the one example.

Two rules keep in-process runs fast, and exist because ignoring them once produced tests that
looked like they had hung:

* **Never pass `-a` / `--all` / `--all-models` in an in-process test.** It selects `smollm2`,
  which downloads model weights when it first scores, and `azure-batch`, which uploads to Azure
  blob storage and blocks on a remote batch job. Under `CliRunner` the output is captured, so a
  multi-minute download or a network timeout shows no progress at all. Pass explicit `--model`
  names instead. `azure-batch` is safe to test only through an injected fake client — see
  `tests/test_azure_batch_model.py`.
* **Keep in-process datasets small.** Use a handful of rows written to `tmp_path`, or the bundled
  200-row `demo` dataset. Anything registered at runtime needs the `clean_registry` fixture, since
  the dataset registry is module-level global state that in-process tests would otherwise leak
  between them.

Tests have a 15-second timeout (`pytest-timeout`), so a genuine stall fails with a traceback
rather than requiring you to kill the terminal.
