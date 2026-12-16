"""
ollama_client.py — Local Ollama backend (BACKEND=ollama).

Talks to a locally-running ``ollama serve`` over HTTP instead of loading weights
into this process. The quality filter, context-window builder, archaeological
schema and validate_llm_output() are llm_client_shared.py's, shared with
openrouter_client.py, the service's controlled kind and llm_run.py (local weights, GPU).

Structured output uses Ollama's native ``format`` parameter (a JSON Schema
object, supported since Ollama >= 0.5) — no external constrained-decoding
library needed, unlike the transformers backend's lmformatenforcer.

The prompt is the GPU path's: prompts/system_prompt.txt under the PROMPT_* flags of
the config file (llm_config.txt), with the vocabulary laid out per PROMPT_VOCAB_GROUPING,
and every result carries teater_category_ids (EMIT_CATEGORY_IDS) with a bracketed
homonym's qualifier stripped back off. A run refuses to start when the configured
guardrail wording contradicts the vocabulary (llm_client_shared.prompt_contradictions).

Two input modes, dispatched by file name (same as openrouter_client.py):
  * .csv / *.teitok.xml / *.document.json — line-level enrichment, one Ollama call per
    qualifying line; a record (the record after nlp-enrich) is read through its lines[]
    and is also the default baseline of --document-json-out.
  * .md / .txt — whole-document enrichment, one Ollama call per document.

Model-pull handling: if the requested model isn't in ``ollama list`` (via
GET /api/tags), this triggers ``POST /api/pull`` and streams progress before
the first inference call.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from tqdm import tqdm

import prompt_template
import tool_limits
from atrium_document import canonical_doc_id
from atrium_paradata import ParadataLogger
from llm_client_shared import (
    OUTCOME_EMPTY,
    OUTCOME_FAILED,
    PROGRAM,
    TAXONOMY_CONFIG,
    ReplyTruncated,
    RequestRefused,
    add_document_input,
    attach_category_ids,
    build_document_schema,
    build_document_system_prompt,
    build_schema,
    build_system_prompt,
    category_maps,
    classify_outcome,
    composite_halves_from_config,
    contributes_document_record,
    excluded_prompt_themes,
    has_reader,
    http_error_detail,
    is_document_level,
    is_record_input,
    load_config,
    paradata_config,
    prompt_contradictions,
    repo_path,
    run_document_level,
    run_input_files,
    run_line_level,
    same_record,
    without_category_ids,
    write_document_record,
)
from vocab_manager import VocabularyManager, vocabulary_provenance

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
# The reply cap and the tokens kept free for it are limits since atrium-project#53
# (tool_limits.py: LLM_MAX_NEW_TOKENS, read on every call); these names are their values
# at import. Ollama now receives the cap (num_predict) and the window (num_ctx): it used
# to get neither, so it generated without a cap in its own default context -- 2048 or
# 4096 tokens on most models -- and cut the vocabulary prompt silently.
MAX_NEW_TOKENS = tool_limits.LLM_MAX_NEW_TOKENS.get()
CONTEXT_RESERVED = tool_limits.reserved_tokens()
#: --context-window default: the window the service also assumes for this backend.
DEFAULT_CONTEXT_WINDOW = tool_limits.BACKEND_CONTEXT_WINDOW["ollama"]
_DOC_INPUT_EXTENSIONS = {".md", ".txt"}


def ensure_model_pulled(host: str, model: str, session: requests.Session, timeout: int) -> None:
    """Checks GET /api/tags; if `model` is missing, streams POST /api/pull."""
    try:
        resp = session.get(f"{host}/api/tags", timeout=timeout)
        resp.raise_for_status()
        available = {m.get("name") for m in resp.json().get("models", []) if m.get("name")}
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {host} — is 'ollama serve' running? ({exc})"
        ) from exc

    # A model counts as present only under its EXACT tag. Ollama resolves an
    # untagged request to ':latest', so treat a bare name (no ':') as satisfied
    # by '<name>:latest' too — but NOT by a *different* tag of the same family:
    # requesting 'qwen2.5:7b' must still pull it even when 'qwen2.5:14b' is
    # already installed.
    if model in available:
        return
    if ":" not in model and f"{model}:latest" in available:
        return

    print(f"[ollama] Model '{model}' not found locally — pulling…")
    with session.post(f"{host}/api/pull", json={"name": model}, stream=True, timeout=None) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                status = json.loads(line).get("status", "")
            except json.JSONDecodeError:
                continue
            if status:
                print(f"  [pull] {status}")
    print(f"[ollama] Model '{model}' ready.")


def make_chat_fn(
    session: requests.Session,
    host: str,
    model: str,
    schema: dict,
    max_retries: int,
    timeout: int,
    num_ctx: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
):
    """Returns a llm_client_shared.ChatFn bound to this Ollama model/session.

    ``num_ctx`` is the context window Ollama loads the model with (default
    ``LLM_CONTEXT_WINDOW``), ``max_new_tokens`` the reply cap sent as ``num_predict``
    (default ``LLM_MAX_NEW_TOKENS``). Only a timeout, a connection error, HTTP 429 or 5xx
    is retried; another 4xx is :class:`RequestRefused`, with Ollama's reply. A reply cut
    at the cap (``done_reason == "length"``) raises :class:`ReplyTruncated`
    (atrium-project#53).
    """

    def chat_fn(messages: List[Dict[str, str]]) -> str:
        cap = max_new_tokens if max_new_tokens is not None else tool_limits.LLM_MAX_NEW_TOKENS.get()
        window = num_ctx if num_ctx is not None else tool_limits.context_window()
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0.0, "num_ctx": window, "num_predict": cap},
        }

        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = session.post(f"{host}/api/chat", json=body, timeout=timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(http_error_detail(resp, 200))
                if resp.status_code >= 400:
                    raise RequestRefused(f"Ollama refused the request: {http_error_detail(resp)}")
                data = resp.json()
                if data.get("done_reason") == "length":
                    raise ReplyTruncated(
                        f"Ollama cut the reply at {cap} tokens (LLM_MAX_NEW_TOKENS); it is not used.",
                        cap,
                    )
                return data["message"]["content"]
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(min(2**attempt, 15))
        raise RuntimeError(f"Ollama request failed after {max_retries} attempts: {last_exc}")

    return chat_fn


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="llm_config.txt", help="Shared config file.")
    parser.add_argument(
        "--input", type=Path, default=None, help="File or directory (overrides INPUT_DIR)."
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Overrides OUTPUT_DIR.")
    parser.add_argument("--model", default=None, help="Ollama model tag, e.g. 'qwen2.5:7b'.")
    parser.add_argument(
        "--host", default=None, help="Overrides OLLAMA_HOST / http://localhost:11434."
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW,
        help="Model context window, for vocab-truncation budget; also sent to Ollama as num_ctx.",
    )
    parser.add_argument(
        "--skip-pull-check", action="store_true", help="Skip the /api/tags + auto-pull step."
    )
    parser.add_argument(
        "--detail",
        choices=["full", "standard", "minimal"],
        default="full",
        help=(
            "Kept for compatibility, with no effect: record schema 2.0 holds no regenerable.markdown "
            "recipe (atrium-project#84), which this profile used to be recorded in."
        ),
    )
    parser.add_argument(
        "--document-json-dir",
        type=Path,
        default=None,
        help=(
            "Enable the paired per-document record (atrium_document.py): read "
            "<doc_id>.document.json from this dir as the baseline and write it back with "
            "keyword-extract's enrichment block updated. Other tools' blocks pass through."
        ),
    )
    # Kept identical to openrouter_client.py's pair (atrium-project#10, J5): the two
    # clients mirror each other line-for-line, and these two flags were simply never
    # ported when issue #13 added them there — not a decision. An E2E stage that pipes
    # `--document-json <prev> --document-json-out <next>` could not use this backend at all.
    parser.add_argument(
        "--document-json",
        type=Path,
        default=None,
        help=(
            "Single-file convenience form of --document-json-dir (issue #13): baseline "
            "ATRIUM Document JSON for a ONE-document run (--input must be a single file, "
            "not a directory). Mutually redirects into --document-json-dir internally. "
            "Default: the input itself when it is a record (*.document.json)."
        ),
    )
    parser.add_argument(
        "--document-json-out",
        type=Path,
        default=None,
        help="Exact path to write the updated ATRIUM Document JSON. Pairs with --document-json "
        "or with --input pointed at a single file.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-request timeout — local inference can be slow on CPU.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)

    host = (
        args.host
        or os.environ.get("OLLAMA_HOST")
        or config.get("OLLAMA_HOST")
        or DEFAULT_OLLAMA_HOST
    ).rstrip("/")
    model = args.model or config.get("OLLAMA_MODEL")
    if not model:
        print(
            "[ERROR] No model: pass --model or set OLLAMA_MODEL in llm_config.txt.", file=sys.stderr
        )
        sys.exit(1)

    input_path = args.input or Path(config.get("INPUT_DIR", "data_samples/DOC_LINE_CATEG"))
    vocab_path = str(repo_path(config.get("VOCAB_PATH", "data_samples/vocab/union_nested.json")))
    paradata_dir = config.get("PARADATA_DIR", "paradata")

    model_suffix = model.replace(":", "_").replace(".", "").replace("/", "_")
    output_base = Path(config.get("OUTPUT_DIR", "data_samples/KW_PER_DOC_LLM"))
    output_dir = args.output_dir or (output_base.parent / f"{output_base.name}_{model_suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)

    include_non_text = config.get("INCLUDE_NON_TEXT", "true").lower() == "true"
    min_char_count = int(config.get("MIN_CHAR_COUNT", "3"))
    min_char_non_text = int(config.get("MIN_CHAR_NON_TEXT", "8"))
    min_alpha_ratio_non_text = float(config.get("MIN_ALPHA_RATIO_NON_TEXT", "0.40"))
    # M7 (issue #6): the id passthrough stays behind a switch, as in llm_run.py.
    emit_category_ids = config.get("EMIT_CATEGORY_IDS", "true").lower() == "true"

    print(
        f"\n=== LLM Semantic Enrichment Pipeline (BACKEND=ollama) ===\n    host:    {host}\n    model:   {model}\n    output:  {output_dir}\n"
    )

    session = requests.Session()
    if not args.skip_pull_check:
        ensure_model_pulled(host, model, session, timeout=args.timeout)

    # D3 (issue #6): which vocabulary build the prompt carried, and its sources' licences.
    provenance = vocabulary_provenance(vocab_path)
    logger = ParadataLogger(
        program=PROGRAM,
        config={
            **paradata_config(config),
            "backend": "ollama",
            "model": model,
            "host": host,
            **({"vocabulary": provenance} if provenance else {}),
        },
        paradata_dir=paradata_dir,
        config_dir=str(Path(__file__).resolve().parent),
        output_types=["json"],
    )
    # The config file, the vocabulary, the prompt template and the composite halves read, by file
    # name and SHA-512 (atrium-project#84 decisions 1, 2).
    logger.add_input_files(*run_input_files(config, vocab_path, config_file=args.config))
    print(prompt_template.describe(config))
    for component in provenance.get("components", []):
        logger.log_component(component)

    with logger:
        vocab_mgr = VocabularyManager(
            vocab_path=vocab_path, config_path=str(repo_path(TAXONOMY_CONFIG))
        )
        # auto_sync=False: never harvest inside a pipeline run. Besides the
        # multi-minute OAI-PMH round trip, the sync path can no longer build a
        # usable vocabulary — fetch_amcr_vocab() emits bare {"cs", "en"} pairs
        # with no "source"/"scheme", so assign_theme() drops every term into
        # "Other", which excluded_prompt_themes() withholds from the prompt. The
        # result is an enum holding only "Nerelevantní (meta-text)", which then
        # rejects every correct answer the model gives as a validation error.
        # A missing vocabulary is a configuration fault: say so and stop.
        vocab_data = vocab_mgr.load(auto_sync=False)

        # Which themes reach the model is a taxonomy_config decision (in_prompt),
        # not a literal in the prompt builder — see excluded_prompt_themes().
        excluded_themes = excluded_prompt_themes(vocab_mgr)

        # The build refuses a vocabulary whose guardrail contradicts the wording the config
        # selects; a run under another config could still send one. Refuse that too.
        contradictions = prompt_contradictions(vocab_mgr, config)
        if contradictions:
            print(
                "[ERROR] the prompt contradicts the vocabulary: " + "; ".join(contradictions),
                file=sys.stderr,
            )
            sys.exit(1)

        max_input_tokens = args.context_window - CONTEXT_RESERVED
        line_prompt, line_terms = build_system_prompt(
            vocab_data,
            max_tokens=max_input_tokens,
            excluded_themes=excluded_themes,
            prompt_config=config,
        )
        doc_prompt, doc_terms = build_document_system_prompt(
            vocab_data,
            max_tokens=max_input_tokens,
            excluded_themes=excluded_themes,
            prompt_config=config,
        )
        halves = composite_halves_from_config(config)
        # Several terms a line, the most relevant first (TERMS_PER_LINE, #2): the schema asks for
        # what the prompt asks for, so no further term is dropped on the way.
        terms_per_line = prompt_template.resolve_terms_per_line(config)
        LineModel = build_schema(line_terms, halves, terms_per_line)
        DocModel = build_document_schema(doc_terms, halves, terms_per_line)
        line_maps = category_maps(vocab_data, line_terms, excluded_themes)
        doc_maps = category_maps(vocab_data, doc_terms, excluded_themes)

        line_chat_fn = make_chat_fn(
            session,
            host,
            model,
            LineModel.model_json_schema(),
            args.max_retries,
            args.timeout,
            num_ctx=args.context_window,
        )
        doc_chat_fn = make_chat_fn(
            session,
            host,
            model,
            DocModel.model_json_schema(),
            args.max_retries,
            args.timeout,
            num_ctx=args.context_window,
        )

        if input_path.is_file():
            input_files = [input_path]
        else:
            input_files = sorted(
                p
                for p in input_path.iterdir()
                if p.suffix.lower() in _DOC_INPUT_EXTENSIONS
                or is_record_input(p)
                or p.suffix.lower() == ".csv"
                or p.name.lower().endswith(".teitok.xml")
            )

        # Fail before spending anything on a file no branch can read. Directory
        # enumeration above already filters to readable types, so in practice this
        # catches an explicit --input naming the wrong thing — which is exactly how
        # a *.document.json record used to reach the line-level branch and enrich
        # nothing while exiting 0 (atrium-project run 34039707673).
        unreadable = [p for p in input_files if not has_reader(p)]
        if unreadable:
            print(
                "[ERROR] no reader for: "
                + ", ".join(p.name for p in unreadable)
                + ". Expected .csv / *.teitok.xml / *.document.json (line-level) or "
                ".md / .txt (document-level). Convert a PDF or DOCX with "
                "atrium-digital-convert and send its record.",
                file=sys.stderr,
            )
            sys.exit(1)

        # --document-json/--document-json-out (issue #13, ported for atrium-project#10 J5):
        # a single-file convenience wrapper around the existing, working --document-json-dir
        # path below. Redirect into it here so the write_document_record() call site further
        # down needs no changes at all.
        doc_json_scratch_dir: Optional[Path] = None
        if args.document_json or args.document_json_out:
            if len(input_files) != 1:
                print(
                    f"[document] --document-json/-out require exactly one input file, "
                    f"got {len(input_files)} — skipping the document record for this run",
                    file=sys.stderr,
                )
            else:
                doc_json_scratch_dir = Path(tempfile.mkdtemp(prefix="atrium_document_json_"))
                # A record input is its own baseline unless one is named: its lines are
                # what was enriched, so the record they came from is what gets the block.
                baseline = args.document_json or (
                    input_files[0] if is_record_input(input_files[0]) else None
                )
                if baseline:
                    if not Path(baseline).exists():
                        print(
                            f"[document] baseline {baseline} not found — "
                            "emitting keyword-extract's own part only",
                            file=sys.stderr,
                        )
                    else:
                        # Must agree with the loop's derivation below, or the copy is
                        # filed under a name write_document_record() never looks for
                        # (atrium-project#10, D1).
                        doc_id = canonical_doc_id(input_files[0])
                        shutil.copyfile(baseline, doc_json_scratch_dir / f"{doc_id}.document.json")
                args.document_json_dir = doc_json_scratch_dir

        total_processed = total_errors = total_aborted = 0
        # Documents whose pass failed (an inference error, an abort) or raised: each writes
        # nothing, and any of them fails the run (D13, atrium-project#84).
        failed_docs: list = []
        #: doc_id -> the record THIS RUN wrote. See openrouter_client.py: the scratch dir
        #: already holds the caller's baseline, so it cannot be discovered by globbing.
        document_records: dict = {}
        for f in tqdm(input_files, desc="Documents", unit="doc", dynamic_ncols=True):
            # canonical_doc_id(), never Path.stem (atrium-project#10, D1). `.stem` strips
            # only the LAST extension, so an accepted `CTX000000001.teitok.xml` input gave
            # the doc_id `CTX000000001.teitok`; write_document_record() then looked for a
            # baseline named `CTX000000001.teitok.document.json`, which no upstream tool
            # ever writes, so DocumentRecord.open() fell back to rule 3 and DISCARDED every
            # upstream block (pages/lines/entities/translations) — emitting an orphan record
            # under a doc_id nothing else in the pipeline uses. llm_run.py has always
            # derived it correctly; this loop and openrouter_client.py's were the two that did not.
            doc_id = canonical_doc_id(f)
            out_file = output_dir / f"{doc_id}_enriched.json"
            if out_file.exists():
                logger.log_skip(f.name, "already_exists")
                continue

            try:
                document_mode = is_document_level(f)
                if document_mode:
                    results, stats = run_document_level(f, doc_chat_fn, doc_prompt, DocModel)
                else:
                    results, stats = run_line_level(
                        f,
                        line_chat_fn,
                        line_prompt,
                        LineModel,
                        include_non_text=include_non_text,
                        min_char_count=min_char_count,
                        min_char_non_text=min_char_non_text,
                        min_alpha_ratio_non_text=min_alpha_ratio_non_text,
                        max_consecutive_errors=tool_limits.LLM_MAX_CONSECUTIVE_ERRORS.get(),
                    )
                # Always with the IDs: a record written from these results carries every term's
                # concept IDs (atrium-project#84, 13 December); EMIT_CATEGORY_IDS=false drops them
                # from this run's own result file only.
                attach_category_ids(results, *(doc_maps if document_mode else line_maps))

                total_processed += stats["processed"]
                total_errors += stats["skipped_error"]
                total_aborted += int(bool(stats.get("aborted")))

                outcome = classify_outcome(results, stats)

                if outcome == OUTCOME_FAILED:
                    # Any failed row fails the document, results for the other rows included: an
                    # incomplete pass writes nothing, as the service answers an error (D13).
                    tqdm.write(
                        f"  -> nothing written for {f.name}: {stats['skipped_error']} inference "
                        f"error(s){', aborted' if stats.get('aborted') else ''}"
                    )
                    logger.log_skip(
                        f.name, "Inference failed; an incomplete document writes nothing."
                    )
                    failed_docs.append(f.name)
                elif results:
                    with open(out_file, "w", encoding="utf-8") as out_f:
                        json.dump(
                            results if emit_category_ids else without_category_ids(results),
                            out_f,
                            indent=4,
                            ensure_ascii=False,
                        )
                    # The document read (a record as `atrium/document-json`) and the keywords
                    # written, by name and SHA-512.
                    add_document_input(logger, f)
                    logger.add_output_files(out_file)
                    tqdm.write(f"  -> {len(results)} records -> {out_file.name}")
                    logger.log_success("json", count=1)
                    logger.log_document_success()
                elif outcome == OUTCOME_EMPTY:
                    # Asked, answered, nothing there. Distinct from both branches below
                    # and said out loud so a CI log shows which one happened
                    # (atrium-project#49).
                    tqdm.write(f"  -> 0 records: the model located nothing enrichable in {f.name}")
                    logger.log_skip(f.name, "No records produced (model located nothing).")
                else:  # OUTCOME_NOT_ASKED
                    tqdm.write(
                        f"  -> 0 records: nothing in {f.name} was ever sent to the model "
                        f"({stats['skipped_filter']} line(s) dropped by the quality filter)"
                    )
                    logger.log_skip(f.name, "No records produced (nothing reached the model).")

                # Written for a verdict of "nothing here" exactly as for a verdict with
                # items in it, and withheld only when there is no verdict at all — see
                # openrouter_client.py for the same reasoning and atrium-project#49 for
                # what conflating the two cost.
                if args.document_json_dir is not None and contributes_document_record(
                    results, stats
                ):
                    record_path = write_document_record(
                        doc_id,
                        results,
                        args.document_json_dir,
                        # Same directory the prompt vocabulary was loaded from, so
                        # entities[].pid resolves against the artifacts this run actually
                        # used rather than resolve_pid's built-in default path.
                        vocab_dir=os.path.dirname(vocab_path) or ".",
                        logger=logger,
                        # The record read is named once (above), not again as the baseline.
                        log_input=not same_record(f, args.document_json_dir, doc_id),
                    )
                    if record_path is not None:
                        document_records[doc_id] = Path(record_path)

            except Exception as exc:
                tqdm.write(f"  Critical error on {f.name}: {exc}")
                logger.log_skip(f.name, str(exc))
                failed_docs.append(f.name)

        print(
            f"\n=== Run complete ===\n"
            f"    records enriched:  {total_processed}\n"
            f"    inference errors:  {total_errors}\n"
            f"    aborted documents: {total_aborted}\n"
            f"    files processed:   {len(input_files)}\n"
        )
        # A run that exits 1 below says so in its paradata too, not completed (D13): a document
        # failed, or there is no enrichment verdict to hand back as --document-json-out.
        if failed_docs:
            logger.fail(f"{len(failed_docs)} of {len(input_files)} document(s) failed")
        elif doc_json_scratch_dir is not None and args.document_json_out and not document_records:
            logger.fail("no enrichment verdict to write to --document-json-out")
        logger.finalize(input_total=len(input_files))

        if doc_json_scratch_dir is not None and args.document_json_out:
            # `document_records`, NOT a glob of the scratch dir: that dir is seeded with a
            # copy of `--document-json` before the loop runs, so a glob cannot tell a record
            # this run WROTE from the baseline it was HANDED (atrium-project#49).
            if not document_records:
                print(
                    f"[document] keyword-extract contributed no enrichment verdict, so "
                    f"{args.document_json_out} was NOT written. The baseline passed in via "
                    f"--document-json is unchanged and is NOT this stage's output — "
                    f"re-emitting it would claim a contribution that did not happen. "
                    f"See the per-document lines above for which outcome this was.",
                    file=sys.stderr,
                )
                sys.exit(1)
            out_path = Path(args.document_json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(next(iter(document_records.values())), out_path)
            print(f"[document] Record written → {out_path}", flush=True)

        if failed_docs:
            sys.exit(1)


if __name__ == "__main__":
    main()
