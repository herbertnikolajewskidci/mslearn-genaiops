"""
Complete Cloud Evaluation Script for Trail Guide Agent

Runs the full evaluation pipeline:
1. Uploads evaluation dataset to Microsoft Foundry
2. Creates evaluation definition with quality evaluators
3. Runs evaluation and polls for completion
4. Retrieves and displays results

Evaluates: Intent Resolution, Relevance, and Groundedness
"""

import os
import sys
import time
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from openai.types.eval_create_params import DataSourceConfigCustom
from openai.types.evals.create_eval_jsonl_run_data_source_param import (
    CreateEvalJSONLRunDataSourceParam,
    SourceFileID,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()  # reads variables from the .env file in your project root

endpoint              = os.environ.get("AZURE_AI_PROJECT_ENDPOINT")
model_deployment_name = os.environ.get("MODEL_NAME", "gpt-5-mini")
dataset_name          = "trail-guide-evaluation-dataset"

# Version is derived from the dataset file content so that editing the JSONL
# always produces a NEW Foundry dataset version. Foundry refuses to overwrite
# an existing name+version, so a static version string would silently re-use
# a stale dataset and evaluate the wrong rows.
DATASET_FILE = Path(__file__).parent.parent.parent / "data" / "trail_guide_evaluation_dataset.jsonl"

def _content_version() -> str:
    """Return a short content hash of the dataset file (or 'local' if absent)."""
    if not DATASET_FILE.exists():
        return "local"
    digest = hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest()[:8]
    return f"local-{digest}"

dataset_version       = os.environ.get("DATASET_VERSION") or _content_version()

# The script writes a plain-text summary here when it finishes.
# This file is committed to the branch so the GitHub Actions workflow
# can read it and post results as a PR comment — no re-running needed.
RESULTS_FILE = Path("evaluation_results.txt")

if not endpoint:
    print("ERROR: AZURE_AI_PROJECT_ENDPOINT is not set.")
    print("       Add it to your .env file and try again.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Azure clients
# ---------------------------------------------------------------------------

# AIProjectClient connects to your Azure AI Foundry project
project_client = AIProjectClient(
    endpoint=endpoint,
    credential=DefaultAzureCredential(),
)

# The OpenAI-compatible client exposes the Evals API
client = project_client.get_openai_client()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    """Print a clearly visible section header to make the log easy to skim."""
    print(f"\n{'=' * 80}")
    print(f"{title}")
    print(f"{'=' * 80}")


# ---------------------------------------------------------------------------
# Step 1 – Upload the evaluation dataset
# ---------------------------------------------------------------------------

def upload_dataset() -> str:
    """
    Upload the JSONL evaluation dataset to Azure AI Foundry and return its ID.

    The dataset is a list of JSON objects, each containing:
      - query        : the user question sent to the agent
      - response     : the agent's answer
      - ground_truth : the expected correct answer (used by some evaluators)
    """
    section("Step 1: Uploading evaluation dataset")

    dataset_path = DATASET_FILE

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}.\n"
            "Make sure you are running the script from the repository root."
        )

    line_count = sum(1 for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"\nDataset: {dataset_path.name} ({line_count} items)")
    print(f"Version: {dataset_version}")
    print("Uploading...")

    try:
        data_id = project_client.datasets.upload_file(
            name=dataset_name,
            version=dataset_version,
            file_path=str(dataset_path),
        ).id
        print(f"\n✓ Dataset uploaded successfully")

    except Exception as upload_error:
        # If this version was already uploaded in a previous run, reuse it.
        # Foundry does not allow uploading the same name+version twice.
        if "already exists" in str(upload_error):
            print(f"\n  Dataset version {dataset_version} already exists in Foundry.")
            print(f"  Retrieving existing dataset ID...")
            dataset_obj = project_client.datasets.get(name=dataset_name, version=dataset_version)
            data_id = dataset_obj.id
            print(f"  ✓ Using existing dataset")
        else:
            # Any other upload error is unexpected — re-raise so main() catches it
            raise

    print(f"  Dataset ID: {data_id}")
    return data_id


# ---------------------------------------------------------------------------
# Step 2 – Create the evaluation definition
# ---------------------------------------------------------------------------

def create_evaluation_definition():
    """
    Register an evaluation definition in Foundry.

    This tells the platform:
      - What data schema to expect (query / response / ground_truth)
      - Which built-in evaluators to run and how to map dataset fields to them

    Returns the evaluation object (its ID is needed in later steps).
    """
    section("Step 2: Creating evaluation definition")

    print(f"\nConfiguration:")
    print(f"  Judge Model: {model_deployment_name}")
    print(f"  Evaluators: Intent Resolution, Relevance, Groundedness")

    # Tell Foundry the shape of each record in the dataset
    data_source_config = DataSourceConfigCustom(
        type="custom",
        item_schema={
            "type": "object",
            "properties": {
                "query":        {"type": "string"},
                "response":     {"type": "string"},
                "ground_truth": {"type": "string"},
            },
            "required": ["query", "response", "ground_truth"],
        },
    )

    # Each entry names a built-in evaluator and maps dataset columns to its
    # expected parameters using the {{item.<column>}} template syntax.
    testing_criteria = [
        {
            "type": "azure_ai_evaluator",
            "name": "intent_resolution",
            "evaluator_name": "builtin.intent_resolution",
            "initialization_parameters": {"deployment_name": model_deployment_name},
            "data_mapping": {
                "query":    "{{item.query}}",
                "response": "{{item.response}}",
            },
        },
        {
            "type": "azure_ai_evaluator",
            "name": "relevance",
            "evaluator_name": "builtin.relevance",
            "initialization_parameters": {"deployment_name": model_deployment_name},
            "data_mapping": {
                "query":    "{{item.query}}",
                "response": "{{item.response}}",
            },
        },
        {
            "type": "azure_ai_evaluator",
            "name": "groundedness",
            "evaluator_name": "builtin.groundedness",
            "initialization_parameters": {"deployment_name": model_deployment_name},
            "data_mapping": {
                "query":    "{{item.query}}",
                "response": "{{item.response}}",
                "context":  "{{item.ground_truth}}",
            },
        },
    ]

    print("\nCreating evaluation...")
    eval_object = client.evals.create(
        name="Trail Guide Quality Evaluation",
        data_source_config=data_source_config,
        testing_criteria=testing_criteria,
    )

    print(f"\n✓ Evaluation definition created")
    print(f"  Evaluation ID: {eval_object.id}")
    return eval_object


# ---------------------------------------------------------------------------
# Step 3 – Start the evaluation run
# ---------------------------------------------------------------------------

def run_evaluation(eval_object, data_id):
    """
    Start a cloud evaluation run that scores every record in the dataset.

    The run is asynchronous — Foundry processes items in parallel in the cloud.
    We get a run object immediately; its status starts as 'queued' or 'running'.
    """
    section("Step 3: Running cloud evaluation")

    eval_run = client.evals.runs.create(
        eval_id=eval_object.id,
        name="trail-guide-baseline-eval",
        data_source=CreateEvalJSONLRunDataSourceParam(
            type="jsonl",
            source=SourceFileID(
                type="file_id",
                id=data_id,
            ),
        ),
    )

    print(f"\n✓ Evaluation run started")
    print(f"  Run ID: {eval_run.id}")
    print(f"  Status: {eval_run.status}")
    print(f"\nRuntime scales with item count x number of evaluators (3 judges per item).")
    return eval_run


# ---------------------------------------------------------------------------
# Step 4 – Poll until the run finishes
# ---------------------------------------------------------------------------

def poll_for_results(eval_object, eval_run):
    """
    Repeatedly check the run status every 10 seconds until it is 'completed'.

    Returns the final run object (which contains the report URL and results).
    Exits with code 1 if the run fails so CI pipelines surface the error.
    """
    section("Step 4: Polling for completion")

    start_time = time.time()
    while True:
        run = client.evals.runs.retrieve(
            run_id=eval_run.id,
            eval_id=eval_object.id,
        )

        elapsed = int(time.time() - start_time)

        if run.status == "completed":
            print(f"\n\n✓ Evaluation completed in {elapsed} seconds")
            break
        elif run.status == "failed":
            # Raise so main() catches it, writes RESULTS_FILE, then exits
            error_detail = getattr(run, "error", None) or "No additional details available."
            raise RuntimeError(
                f"Evaluation run failed after {elapsed}s.\n"
                f"  Eval ID : {eval_object.id}\n"
                f"  Run ID  : {eval_run.id}\n"
                f"  Error   : {error_detail}\n"
                f"  To inspect: open Azure AI Foundry portal > Evaluations"
            )
        else:
            # Overwrite the same line so the terminal isn't flooded
            print(f"  [{elapsed}s] Status: {run.status}", end="\r", flush=True)
            time.sleep(10)

    return run


# ---------------------------------------------------------------------------
# Step 5 – Collect scores and save results
# ---------------------------------------------------------------------------

def retrieve_and_display_results(eval_object, run):
    """
    Fetch per-item evaluator outputs, compute aggregate statistics, print a
    human-readable summary, and write the same summary to RESULTS_FILE.

    Scores are on a 1-5 scale; a score >= 3 is considered a pass.

    The written file is intended to be committed to the branch so the
    GitHub Actions workflow can read it without re-running the evaluation.

    Returns the raw list of output items for any further inspection.
    """
    section("Step 5: Retrieving results")

    print(f"\nEvaluation Summary")

    # Retrieve every scored item from the run
    output_items = list(
        client.evals.runs.output_items.list(
            run_id=run.id,
            eval_id=eval_object.id,
        )
    )

    def _field(obj, *names):
        """Read the first present key from a dict-like or model-like object."""
        for name in names:
            if isinstance(obj, dict):
                if name in obj:
                    return obj[name]
            elif hasattr(obj, name):
                return getattr(obj, name)
        return None

    total_items = len(output_items)

    # Errors are reported PER EVALUATOR RESULT, not per item: a failed judge call
    # comes back as {'metric': ..., 'score': None, 'status': 'error'} while the
    # enclosing item still reports status == 'completed'. Checking item.status
    # therefore hides every failed judge call and yields a false green.
    scores: dict[str, list[float]] = {
        "intent_resolution": [],
        "relevance":         [],
        "groundedness":      [],
    }
    failed_results: list[tuple[int, str]] = []   # (datasource_item_id, metric)

    for item in output_items:
        item_id = _field(item, "datasource_item_id", "item_id")
        for result in (_field(item, "results") or []):
            metric = _field(result, "metric", "name")
            value  = _field(result, "score")
            status = _field(result, "status")
            if metric not in scores:
                continue
            if value is None or status == "error":
                failed_results.append((item_id, metric))
            else:
                scores[metric].append(float(value))

    # Items that carry an item-level error on top of the result-level ones
    errored_items = [
        item for item in output_items if _field(item, "status") == "error"
    ]

    # The run's own rollup is the authority on item-level pass/fail
    run_counts = getattr(run, "result_counts", None)
    run_errored = getattr(run_counts, "errored", None) if run_counts else None

    # Any missing judge call means the averages below are computed on a partial
    # sample and must not be presented as a clean pass.
    incomplete = bool(failed_results) or bool(errored_items) or (run_errored or 0) > 0

    if failed_results:
        print(f"\n  ⚠ {len(failed_results)} judge call(s) failed and were NOT scored:")
        for item_id, metric in failed_results:
            print(f"      item {item_id}: {metric}")
    if errored_items:
        print(f"\n  ⚠ {len(errored_items)} item(s) errored during evaluation.")
        print(f"    First error: {getattr(errored_items[0], 'error', 'details unavailable')}")
    if incomplete:
        print(f"\n  ⚠ INCOMPLETE EVALUATION — averages below cover a partial sample.")
        print(f"    Usual cause: the judge deployment hit its token rate limit (429).")
        print(f"    Check quota, then re-run. Do not treat these scores as final.")

    # --- Build summary text (printed to console and written to file) ---
    # Everything written to `lines` ends up both on screen and in the file,
    # so the file always has useful content regardless of whether scores loaded.

    metric_labels = {
        "intent_resolution": "Intent Resolution",
        "relevance":         "Relevance        ",
        "groundedness":      "Groundedness     ",
    }

    lines = [
        "=" * 80,
        " Trail Guide Agent - Evaluation Results",
        "=" * 80,
        f"\n  Eval ID      : {eval_object.id}",
        f"  Run ID       : {run.id}",
        f"  Duration     : {getattr(run, 'duration', None) or 'n/a'}",
        f"  Total items  : {total_items}",
        f"  Errored items: {len(errored_items)}",
        f"  Failed judge calls: {len(failed_results)}",
        "\nAverage Scores (1-5 scale, threshold: 3)",
    ]

    any_scores = False
    pass_lines = ["\nPass Rates (score >= 3)"]

    for key, label in metric_labels.items():
        values = scores[key]
        suffix = "" if len(values) == total_items else f"  [INCOMPLETE: expected {total_items}]"
        if values:
            any_scores = True
            avg  = sum(values) / len(values)
            rate = sum(1 for v in values if v >= 3) / len(values) * 100
            lines.append(f"  {label}: {avg:.2f} (n={len(values)}/{total_items}){suffix}")
            pass_lines.append(f"  {label}: {rate:.1f}%{suffix}")
        else:
            lines.append(f"  {label}: no score returned (n=0/{total_items}){suffix}")
            pass_lines.append(f"  {label}: n/a{suffix}")

    if not any_scores:
        # Scores missing — the evaluation may have completed but returned no
        # evaluator_outputs. Open the Report URL above to inspect in the portal.
        lines.append("  No scores returned — open Azure AI Foundry portal > Evaluations for details.")
        pass_lines.append("  No scores returned.")

    lines.extend(pass_lines)

    if incomplete:
        lines.append("")
        lines.append("  VERDICT: INCOMPLETE — judge calls failed (likely 429 rate limit).")
        lines.append("  Scores above are not a valid quality signal. Fix quota, then re-run.")

    summary = "\n".join(lines)

    print(summary)

    # Write to file so the GitHub Actions 'comment' job can read it directly
    RESULTS_FILE.write_text(summary, encoding="utf-8")
    print(f"\n  Results saved to {RESULTS_FILE}")
    print(f"  Commit this file so the GitHub Actions workflow can read it.")

    # Emit report_url as a GitHub Actions step output when running in CI
    report_url = getattr(run, "report_url", None) or (
        f"{endpoint.rstrip('/')}/evaluations/{eval_object.id}/runs/{run.id}"
    )
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as gh_out:
            gh_out.write(f"report_url={report_url}\n")
        print(f"  GitHub Actions output set: report_url={report_url}")

    return output_items


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full evaluation pipeline step by step."""
    section(" Trail Guide Agent - Cloud Evaluation")
    print(f"\nConfiguration:")
    print(f"  Project: {endpoint}")
    print(f"  Model:   {model_deployment_name}")
    print(f"  Dataset: {dataset_name} (v{dataset_version})")

    try:
        data_id     = upload_dataset()                          # Step 1
        eval_object = create_evaluation_definition()            # Step 2
        eval_run    = run_evaluation(eval_object, data_id)      # Step 3
        run         = poll_for_results(eval_object, eval_run)   # Step 4
        retrieve_and_display_results(eval_object, run)          # Step 5

        section("Cloud evaluation complete")
        print(f"\nNext steps:")
        print(f"  1. Review detailed results in Azure AI Foundry portal")
        print(f"  2. Analyze patterns in successful and failed evaluations")
        print(f"  3. Commit {RESULTS_FILE} and push so the PR workflow can use it")

    except Exception as e:
        error_message = (
            f"{'=' * 80}\n"
            f" Trail Guide Agent - Evaluation FAILED\n"
            f"{'=' * 80}\n"
            f"\nError: {e}\n"
            f"\nTroubleshooting:\n"
            f"  - Verify AZURE_AI_PROJECT_ENDPOINT in .env file\n"
            f"  - Check Azure credentials: az login\n"
            f"  - Ensure GPT-5.1 model is deployed and accessible\n"
            f"  - Ensure the caller has Foundry User access at the AI account scope\n"
            f"  - If you just ran azd up, wait 1-2 minutes for role propagation and retry once\n"
        )
        print(error_message)
        # Write the error to the results file so it's never left empty
        RESULTS_FILE.write_text(error_message, encoding="utf-8")
        sys.exit(1)


if __name__ == "__main__":
    main()
