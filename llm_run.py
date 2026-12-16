"""
llm_run.py — the controlled kind on a model's local weights, on GPUs (vLLM or transformers).

Reads llm_config.txt (MODEL_KEY picks the model from llm_utils.MODEL_REGISTRY), loads the model
and the vocabulary, then enriches every input in INPUT_DIR (or --input): a record
(``*.document.json``), a line table (CSV) or a TEITOK file. Each document gets
``<OUTPUT_DIR>_<model>/<doc_id>_enriched.json`` and, with --document-json-dir (or
--document-json/--document-json-out for one file), its record with keyword-extract's
``enrichment`` block, written by the same code as openrouter_client.py and ollama_client.py
(llm_client_shared.write_document_record). The prompt, the answer schema and the id pass are
llm_client_shared's and prompt_template's, as on every path; only the decoding differs: the
answer is constrained to the vocabulary's labels while the model writes it.

An incomplete document writes nothing and fails the run (exit 1), as the service fails a call
(atrium-project#84, D13). The service never loads weights: it calls OpenRouter or Ollama.
"""

import sys

# pysqlite3(-binary) stands in for a system SQLite too old for the inference stack, where a
# node has one. It is in no requirements file, so it is optional: without it the standard
# library's sqlite3 stays, instead of the run dying on its first line.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import datetime  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Set, Tuple  # noqa: E402

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

import llm_utils  # noqa: E402  (side-effect: env-var guard + compat patches)
import prompt_template  # noqa: E402
from atrium_document import canonical_doc_id  # noqa: E402
from atrium_paradata import ParadataLogger  # noqa: E402
from llm_client_shared import (  # noqa: E402
    OUTCOME_EMPTY,
    OUTCOME_FAILED,
    TAXONOMY_CONFIG,
    add_document_input,
    attach_category_ids,
    classify_outcome,
    composite_halves_from_config,
    contributes_document_record,
    excluded_prompt_themes,
    first_letter_variants,
    is_record_input,
    offered_composite_halves,
    paradata_config,
    prompt_contradictions,
    repo_path,
    run_input_files,
    same_record,
    without_category_ids,
    write_document_record,
)
from llm_client_shared import build_schema as _shared_build_schema  # noqa: E402
from llm_utils import (  # noqa: E402
    CONTEXT_RESERVED,
    _check_backend_deps,
    build_prompt_cache,
    count_tokens,
    get_inference_defaults,
    load_config,
    load_model_and_tokenizer,
    load_vllm_engine,
    log_gpu_info,
    log_gpu_memory,
    process_document,
    process_document_vllm,
)
from vocab_manager import (  # noqa: E402
    VOCAB_VARIANTS,
    VocabularyManager,
    vocab_variant_config,
    vocabulary_provenance,
)

#: Each label spelt with the other case of its first letter (llm_client_shared).
_first_letter_variants = first_letter_variants


def build_schema(
    term_names: List[str], halves: Optional[Dict[str, str]] = None, terms_per_line: int = 1
) -> type:
    """The answer schema the model decodes under: ``llm_client_shared.build_schema``, with the
    case variants and the composite halves in the enum, since this path decodes under it (a model
    that began a category with a capital letter could otherwise only finish it as a label spelt
    that way). ``teater_category`` is the most relevant term; with ``terms_per_line`` above 1
    (``TERMS_PER_LINE``, atrium-keyword-extract#2) up to ``terms_per_line - 1`` more follow in
    ``additional_categories``, the more relevant first."""
    if not term_names:
        raise ValueError("term_names is empty — vocabulary failed to load or was fully truncated.")
    return _shared_build_schema(term_names, halves, terms_per_line, variants_in_enum=True)


IdList = List[Dict[str, str]]


def _id_lookup_and_strip_map(terms: List[dict]) -> Tuple[Dict[str, IdList], Dict[str, str]]:
    """From the final surviving term list, build the two small maps ``main()`` needs
    after inference: which record ids back a given enum label (B2/M7), and which
    qualified labels (B3) need the bracket stripped back off for the emitted keyword.

    Keyed by the exact label the model was offered (post-truncation), so a term
    dropped by truncation simply has no entry — ``main()`` falls back to an empty id
    list rather than inventing one for a category the model was never shown.
    """
    id_lookup = {t["cs"]: t["ids"] for t in terms if t.get("ids")}
    strip_map = {t["cs"]: t["bare_cs"] for t in terms if t.get("bare_cs")}
    return id_lookup, strip_map


def build_system_prompt(
    vocab_data: dict,
    tokenizer: Any,
    max_tokens: int,
    skip_truncation: bool = False,
    excluded_themes: Optional[Set[str]] = None,
    prompt_config: Optional[Dict[str, str]] = None,
) -> Tuple[str, List[str], Dict[str, IdList], Dict[str, str]]:
    """Render the thematic vocabulary into a system prompt and return the term list.

    ``excluded_themes`` names the themes to withhold from the model, lower-cased.
    It defaults to ``{"other"}`` — today's hard-coded behaviour — but main() derives it
    from each theme's ``in_prompt`` flag in taxonomy_config.json, so which terms the
    model can reach is a reviewable configuration decision rather than a literal in the
    prompt builder. This matters: a term absent from the prompt is unreachable by
    construction, so withholding one turns "the model was wrong" and "the label was
    withheld" into the same score.

    Returns ``(prompt, surviving_terms, id_lookup, strip_map)``. ``id_lookup`` maps
    each surviving enum label to the full set of ``{source, id}`` records it stands
    for — its own plus every one B1's dedup discarded onto it (issue #6, M7) — for
    ``main()`` to attach as ``teater_category_ids``. ``strip_map`` maps a qualified
    label (B3, e.g. ``"zámek (sídlo elity)"``) back to its bare form, so the emitted
    ``teater_category`` reads ``"zámek"`` while the id set still disambiguates which
    sense was meant. Neither map is serialised into the prompt itself.
    """
    # The instruction text is prompts/system_prompt.txt, not a literal here: which
    # rules reach the model is a config decision (issue #6, C1), and the geographic
    # guardrail in particular has to stay in step with taxonomy_config.json — which it
    # cannot do while it lives in Python that vocab_build.py would have to grep.
    header, examples_footer = prompt_template.render(prompt_config or {})

    # Flattening and the layout live in prompt_template so that `prompt_template.py --full`
    # renders the same prompt this function sends, without importing torch to do it. The layout
    # is PROMPT_VOCAB_GROUPING's (research: the grouping ablation of #6), as llm_client_shared
    # lays it out for the service and the clients; an unknown value is refused.
    prioritised = prompt_template.vocabulary_terms(vocab_data, excluded_themes)
    grouping = prompt_template.resolve_grouping(prompt_config or {})

    def _build_candidate_prompt(term_list: List[dict]) -> str:
        return header + prompt_template.vocabulary_block(term_list, grouping) + examples_footer

    full_prompt = _build_candidate_prompt(prioritised)
    token_count = count_tokens(full_prompt, tokenizer)

    _header_tok = count_tokens(header, tokenizer)
    _examples_tok = count_tokens(examples_footer, tokenizer)
    _vocab_tok = token_count - _header_tok - _examples_tok
    print(
        f"[vocab] {len(prioritised)} terms, {token_count} tokens total "
        f"(header: {_header_tok}, vocabulary: {_vocab_tok}, examples: {_examples_tok})"
    )

    if skip_truncation:
        print(
            "[vocab] Prefix caching enabled — skipping truncation, "
            f"injecting full vocabulary ({token_count} tokens)."
        )
        id_lookup, strip_map = _id_lookup_and_strip_map(prioritised)
        return full_prompt, [t["cs"] for t in prioritised], id_lookup, strip_map

    if token_count <= max_tokens:
        print("[vocab] Full vocabulary fits within token budget.")
        id_lookup, strip_map = _id_lookup_and_strip_map(prioritised)
        return full_prompt, [t["cs"] for t in prioritised], id_lookup, strip_map

    print(
        f"[WARN] Vocabulary ({token_count} tokens) exceeds budget "
        f"({max_tokens}). Binary-searching for largest fitting prefix…"
    )

    lo, hi = 0, len(prioritised)
    while lo < hi - 1:
        mid = (lo + hi) // 2
        candidate = _build_candidate_prompt(prioritised[:mid])
        if count_tokens(candidate, tokenizer) <= max_tokens:
            lo = mid
        else:
            hi = mid

    surviving_terms = prioritised[:lo]
    surviving_prompt = _build_candidate_prompt(surviving_terms)
    surviving_cs = [t["cs"] for t in surviving_terms]

    print(
        f"[vocab] Truncated to {len(surviving_cs)} terms "
        f"({count_tokens(surviving_prompt, tokenizer)} tokens)."
    )
    id_lookup, strip_map = _id_lookup_and_strip_map(surviving_terms)
    return surviving_prompt, surviving_cs, id_lookup, strip_map


def _attach_category_ids(
    enriched_results: List[dict],
    id_lookup: Dict[str, List[Dict[str, str]]],
    strip_map: Dict[str, str],
    emit_ids: bool,
) -> None:
    """Post-inference id passthrough (B2/B3/C4) — mutates each record's ``enrichment``
    dict in place. Deliberately done here rather than inside process_document*: the
    inference loop should not need to know about vocabulary internals to run a batch,
    and M7 asked for this to stay easy to disable ("drop it if it will create some
    issues") without touching either backend.

    ``teater_category`` is looked up *before* stripping, since ``id_lookup`` is keyed
    by the label the model actually selected (which may carry a B3 qualifier); the
    output field is then rewritten to the bare label so a qualifier never leaks past
    this pipeline into a downstream index.
    """
    attach_category_ids(enriched_results, id_lookup, strip_map, emit_ids)


def _write_abort_marker(
    out_file: Path,
    stats: Dict[str, int],
    reason: str = "10 consecutive inference errors",
) -> None:
    abort_file = out_file.with_suffix("").with_suffix(".abort.json")
    payload = {
        "aborted": True,
        "abort_reason": reason,
        "processed_before_abort": stats.get("processed", 0),
        "errors_before_abort": stats.get("skipped_error", 0),
        "timestamp_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
    }
    with open(abort_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  -> Abort marker written: {abort_file.name}")


def is_line_input(path: Path) -> bool:
    """Whether ``path`` is an input this runner enriches line by line: a record
    (``*.document.json``), a line table (``.csv``) or a TEITOK file (``*.teitok.xml``). The
    whole-document mode of the batch clients (``.md``/``.txt``) has no local-weights path."""
    name = path.name.lower()
    return is_record_input(path) or name.endswith(".csv") or name.endswith(".teitok.xml")


def collect_input_files(input_path: Path) -> List[Path]:
    """The documents of a run: ``input_path`` itself when it is a file, else the inputs directly
    in the folder, sorted. A file named on purpose that this runner cannot read is refused here,
    before any model is loaded."""
    if input_path.is_file():
        if not is_line_input(input_path):
            raise SystemExit(
                f"[ERROR] {input_path.name}: llm_run.py reads a record (*.document.json), a line "
                "table (.csv) or a TEITOK file (*.teitok.xml)"
            )
        return [input_path]
    if not input_path.is_dir():
        raise SystemExit(f"[ERROR] no input at {input_path}")
    return sorted(p for p in input_path.iterdir() if p.is_file() and is_line_input(p))


def prepare_document_json(
    input_files: List[Path],
    document_json_dir: Optional[Path],
    document_json: Optional[Path],
    document_json_out: Optional[Path],
) -> Optional[Path]:
    """The folder records are read from and written to, as in the batch clients.

    ``--document-json``/``--document-json-out`` are the one-file form of ``--document-json-dir``:
    the baseline (the named one, else the input itself when it is a record) is copied into a
    scratch folder under its canonical name, and that folder is used. Unlike the clients, a
    one-file option with more than one input stops the run here, before the model loads, rather
    than going on without the record that was asked for.
    """
    if not (document_json or document_json_out):
        return document_json_dir
    if len(input_files) != 1:
        raise SystemExit(
            f"[ERROR] --document-json/--document-json-out need exactly one input file, got "
            f"{len(input_files)}; use --document-json-dir for a folder"
        )
    scratch = Path(tempfile.mkdtemp(prefix="atrium_document_json_"))
    baseline = document_json or (input_files[0] if is_record_input(input_files[0]) else None)
    if baseline:
        if not Path(baseline).exists():
            raise SystemExit(f"[ERROR] baseline record {baseline} not found")
        # Filed under the name write_document_record() looks for (atrium-project#10, D1).
        doc_id = canonical_doc_id(input_files[0])
        shutil.copyfile(baseline, scratch / f"{doc_id}.document.json")
    return scratch


def main(
    config_path: str = "llm_config.txt",
    download: Optional[List[str]] = None,
    input_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    document_json_dir: Optional[Path] = None,
    document_json: Optional[Path] = None,
    document_json_out: Optional[Path] = None,
    vocab: Optional[str] = None,
) -> None:
    config = load_config(config_path)
    if vocab:
        # One of the three vocabularies of #2's comparison: its own VOCAB_PATH and OUTPUT_DIR.
        config = vocab_variant_config(config, vocab)

    MODEL_KEY = config.get("MODEL_KEY", "qwen-3.8-27b-it")
    HF_TOKEN = config.get("HF_TOKEN", os.environ.get("HF_TOKEN", None))

    if download is not None:
        # Run where huggingface.co is reachable: a GPU node may not be (HF_HUB_OFFLINE=1),
        # and there a model loads only from the cache, which this fills.
        for key in download or [MODEL_KEY]:
            print(f"=== Downloading {key} into the Hugging Face cache ===")
            folder = Path(llm_utils.download_model_files(key, HF_TOKEN))
            files = [f for f in folder.rglob("*") if f.is_file()]
            size_gb = sum(f.stat().st_size for f in files) / 1024**3
            print(f"    complete: {len(files)} files, {size_gb:.1f} GB in {folder}")
        return
    INPUT_PATH = Path(input_path or config.get("INPUT_DIR", "data_samples/DOC_LINE_CATEG"))
    VOCAB_PATH = str(repo_path(config.get("VOCAB_PATH", "data_samples/vocab/union_nested.json")))
    PARADATA_DIR = config.get("PARADATA_DIR", "paradata")

    _base_out = Path(config.get("OUTPUT_DIR", "data_samples/KW_PER_DOC_LLM"))
    _model_suffix = MODEL_KEY.replace(".", "").replace("-", "_")
    OUTPUT_DIR = Path(output_dir or _base_out.parent / f"{_base_out.name}_{_model_suffix}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    INCLUDE_NON_TEXT = config.get("INCLUDE_NON_TEXT", "true").lower() == "true"
    MIN_CHAR_COUNT = int(config.get("MIN_CHAR_COUNT", "3"))
    MIN_CHAR_NON_TEXT = int(config.get("MIN_CHAR_NON_TEXT", "8"))
    MIN_ALPHA_RATIO_NON_TEXT = float(config.get("MIN_ALPHA_RATIO_NON_TEXT", "0.40"))

    # M7: "list them now and drop it if it will create some issues" — kept behind a
    # config switch rather than hard-wired, so the id passthrough can be turned off
    # without a code change if it does.
    EMIT_CATEGORY_IDS = config.get("EMIT_CATEGORY_IDS", "true").lower() == "true"

    # Transformers backend only: prefill each prompt this many tokens at a time (0 = one pass).
    # vLLM chunks its prefill by itself.
    PREFILL_CHUNK_SIZE = int(config.get("PREFILL_CHUNK_SIZE", "0"))
    # Transformers backend only: prefill the prompt part every line shares once, and start
    # each line from it. vLLM does the same by itself (ENABLE_PREFIX_CACHING).
    REUSE_PROMPT_CACHE = config.get("REUSE_PROMPT_CACHE", "false").lower() == "true"

    infer, sources = get_inference_defaults(MODEL_KEY, config)

    BACKEND = infer["BACKEND"]
    TENSOR_PARALLEL_SIZE = infer["TENSOR_PARALLEL_SIZE"]
    GPU_MEMORY_UTILIZATION = infer["GPU_MEMORY_UTILIZATION"]
    GUIDED_DECODING_BACKEND = infer["GUIDED_DECODING_BACKEND"]
    ENABLE_PREFIX_CACHING = infer["ENABLE_PREFIX_CACHING"]
    VLLM_BATCH_SIZE = infer["VLLM_BATCH_SIZE"]
    MAX_MODEL_LEN = infer["MAX_MODEL_LEN"]
    CPU_OFFLOAD_GB = infer["CPU_OFFLOAD_GB"]

    if BACKEND not in {"transformers", "vllm"}:
        raise ValueError(f"Unknown BACKEND='{BACKEND}'. Must be 'transformers' or 'vllm'.")

    _SRC_LABEL = {
        "config": "← llm_config.txt",
        "model": "  (model default)",
        "global": "  (global default)",
        "forced": "  (enforced — model is vllm_only)",
    }

    print(
        f"\n=== LLM Semantic Enrichment Pipeline ===\n"
        f"    model:   {MODEL_KEY}\n"
        f"    output:  {OUTPUT_DIR}\n"
    )
    print("  Inference parameters:")
    print(f"    {'BACKEND':<26} = {BACKEND:<12}  {_SRC_LABEL[sources['BACKEND']]}")
    if BACKEND == "vllm":
        for key, val in [
            ("TENSOR_PARALLEL_SIZE", TENSOR_PARALLEL_SIZE),
            ("GPU_MEMORY_UTILIZATION", f"{GPU_MEMORY_UTILIZATION:.2f}"),
            ("VLLM_BATCH_SIZE", VLLM_BATCH_SIZE),
            ("MAX_MODEL_LEN", MAX_MODEL_LEN if MAX_MODEL_LEN else "(model native)"),
            ("CPU_OFFLOAD_GB", CPU_OFFLOAD_GB),
            ("ENABLE_PREFIX_CACHING", ENABLE_PREFIX_CACHING),
            ("GUIDED_DECODING_BACKEND", GUIDED_DECODING_BACKEND),
        ]:
            print(f"    {key:<26} = {str(val):<12}  {_SRC_LABEL[sources.get(key, 'global')]}")
    else:
        for key, val in [
            ("PREFILL_CHUNK_SIZE", PREFILL_CHUNK_SIZE or "off"),
            ("REUSE_PROMPT_CACHE", REUSE_PROMPT_CACHE),
        ]:
            source = "config" if key in config else "global"
            print(f"    {key:<26} = {str(val):<12}  {_SRC_LABEL[source]}")
    print(
        "\n  To override any value add it to llm_config.txt. Values marked '← llm_config.txt' are already user-set.\n"
    )

    # The inputs and the record options are checked before the model loads: a run that cannot
    # read its input, or cannot write the record it was asked for, stops before the GPU work.
    collected_inputs = collect_input_files(INPUT_PATH)
    document_json_dir = prepare_document_json(
        collected_inputs, document_json_dir, document_json, document_json_out
    )
    print(
        f"  inputs: {len(collected_inputs)} file(s) in {INPUT_PATH}"
        + (f"; records in {document_json_dir}" if document_json_dir else "")
    )

    _check_backend_deps(BACKEND, MODEL_KEY)
    if llm_utils.hub_offline():
        problem = llm_utils.cached_model_problem(MODEL_KEY)
        if problem:
            raise RuntimeError(
                f"\n  {MODEL_KEY} cannot load on this node: HF_HUB_OFFLINE is set and\n"
                f"  {problem}.\n"
                "  Fetch it where huggingface.co is reachable, with the same HF_HOME:\n"
                f"    python llm_run.py --download {MODEL_KEY}\n"
            )
    log_gpu_info()

    # D3 (issue #6): every run injects the AMCR + TEATER vocabulary into its prompt, and the
    # paradata say which build: its tool version, terms and sources (vocabulary_provenance), and
    # the vocabulary file and its sidecar as input entries by SHA-512 (atrium-project#84). Empty
    # for a legacy or auto-synced vocabulary with no sidecar; a run must not fail over it.
    provenance = vocabulary_provenance(VOCAB_PATH)

    logger = ParadataLogger(
        program="keyword-extract",
        config={
            # HF_TOKEN may be in llm_config.txt; paradata is published with the record, and
            # holds settings only, never a file or folder (atrium-project#84 decision 1(c)).
            **paradata_config(config, local_weights=True),
            "backend": BACKEND,
            "include_non_text": INCLUDE_NON_TEXT,
            "min_char_count": MIN_CHAR_COUNT,
            "min_char_non_text": MIN_CHAR_NON_TEXT,
            "min_alpha_ratio_non_text": MIN_ALPHA_RATIO_NON_TEXT,
            **({"vocabulary": provenance} if provenance else {}),
        },
        paradata_dir=PARADATA_DIR,
        output_types=["json"],
        config_dir=str(Path(__file__).resolve().parent),
    )

    # Both vocabulary sources are CC0 (atrium-project#6) and declared *conditional*
    # in para_config.txt, so a run lists them among its components, each with its own
    # terms, only when named here; no licence is computed (atrium-project#6). Logged per
    # source actually present in the build, not hard-wired to both: an AMCR-only
    # artifact must not claim it used TEATER data.
    # The config file, the vocabulary, the prompt template and the composite halves read, by file
    # name and SHA-512 (decisions 1, 2): the template's entry is what tells two prompts apart.
    logger.add_input_files(*run_input_files(config, VOCAB_PATH, config_file=config_path))
    print(prompt_template.describe(config))
    for component in provenance.get("components", []):
        logger.log_component(component)
    if provenance:
        src = provenance["sources"]
        print(
            f"  vocabulary: {provenance['vocab']['terms']} terms, built by "
            f"{provenance['vocab']['tool_version']}, sources "
            + ", ".join(f"{n} ({v['records']} records)" for n, v in sorted(src.items()))
        )

    with logger:
        vocab_mgr = VocabularyManager(
            vocab_path=VOCAB_PATH, config_path=str(repo_path(TAXONOMY_CONFIG))
        )
        # auto_sync=False, as in the batch clients: a run never harvests the vocabulary; a
        # missing one is a configuration fault, and the run stops.
        vocab_data = vocab_mgr.load(auto_sync=False)

        # Which themes reach the model is a taxonomy_config decision (in_prompt), the same
        # one the service and the clients read (llm_client_shared.excluded_prompt_themes).
        excluded_themes = excluded_prompt_themes(vocab_mgr)

        # The build refuses a vocabulary whose guardrail contradicts the wording the config
        # selects; a run under another config could still send one. Refuse that too.
        contradictions = prompt_contradictions(vocab_mgr, config)
        if contradictions:
            raise RuntimeError(
                "the prompt contradicts the vocabulary: " + "; ".join(contradictions)
            )
        total_terms = sum(
            len(v.get("keywords", {}).get("cs", []))
            if isinstance(v, dict) and "keywords" in v
            else len(v)
            for v in vocab_data.values()
            if isinstance(v, dict)
        )
        if total_terms == 0:
            raise RuntimeError(
                f"Vocabulary is empty: {VOCAB_PATH}. Point VOCAB_PATH at the built vocabulary "
                "(data_samples/vocab/union_nested.json in a checkout, or the release's "
                "atrium-vocabulary-<version>.zip)."
            )
        print(f"=== Vocabulary: {total_terms} terms in {len(vocab_data)} broad categories ===")

        try:
            if BACKEND == "vllm":
                llm_engine, tokenizer, spec = load_vllm_engine(
                    model_key=MODEL_KEY,
                    hf_token=HF_TOKEN,
                    tensor_parallel_size=TENSOR_PARALLEL_SIZE,
                    gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                    guided_decoding_backend=GUIDED_DECODING_BACKEND,
                    enable_prefix_caching=ENABLE_PREFIX_CACHING,
                    max_model_len=MAX_MODEL_LEN,
                    cpu_offload_gb=CPU_OFFLOAD_GB,
                    max_num_seqs=VLLM_BATCH_SIZE or None,
                )
                model = None
                is_gguf = False
                prefix_function = None
                parser = None
            else:
                model, tokenizer, spec = load_model_and_tokenizer(MODEL_KEY, HF_TOKEN)
                llm_engine = None
                is_gguf = spec.get("is_gguf", False)
        except Exception as exc:
            print(f"\n[ERROR] Model loading failed: {type(exc).__name__}: {exc}\n", flush=True)
            raise

        log_gpu_memory(label="after model load")
        # The window the model is served with. vLLM caps it at MAX_MODEL_LEN and rejects a
        # longer prompt outright, so the vocabulary is fitted to that, not to the native
        # window — and prefix caching does not change it: it saves recomputing the prompt,
        # not the room it takes.
        context_window = spec["context_window"]
        if BACKEND == "vllm" and MAX_MODEL_LEN:
            context_window = min(context_window, MAX_MODEL_LEN)
        if spec.get("served_max_model_len"):
            context_window = min(context_window, spec["served_max_model_len"])
        max_input_tokens = context_window - CONTEXT_RESERVED

        system_prompt, surviving_terms, id_lookup, strip_map = build_system_prompt(
            vocab_data,
            tokenizer,
            max_tokens=max_input_tokens,
            excluded_themes=excluded_themes,
            prompt_config=config,
        )
        halves = composite_halves_from_config(config)
        EnrichmentModel = build_schema(
            surviving_terms, halves, terms_per_line=prompt_template.resolve_terms_per_line(config)
        )
        halves_offered = offered_composite_halves(surviving_terms, halves)

        # What shaped the prompt (D3): the template and the vocabulary are input entries by
        # SHA-512 (atrium-project#84 decisions 1, 2); these are the settings that build it from them.
        logger.config["prompt"] = {
            "terms_offered": len(surviving_terms) - 1,
            "context_window": context_window,
            # The category enum takes either case of a label's first letter (build_schema):
            # runs without this key let a capital letter force a proper-noun label.
            "category_case_folding": True,
            # The prompt blocks in force (issue #2: the 2026-10-16 blocks are named here).
            "blocks": prompt_template.rendered_blocks(config),
            # Halves of composites the category may take, mapped back (issue #2, Option 2).
            "composite_halves": len(halves_offered),
        }
        print(
            f"  prompt: {len(surviving_terms) - 1} vocabulary terms offered, served window "
            f"{context_window} tokens"
        )

        # The vocabulary budget, recorded as the service records it (atrium-project#53): a term
        # past the budget is out of the model's reach, so a run scored against the whole
        # vocabulary has to say how much of it the model was offered. A selection of the
        # vocabulary, not a cut of the document: `sampled` (atrium-project#84).
        offered = len(prompt_template.vocabulary_terms(vocab_data, excluded_themes))
        vocab_cut = offered - len(surviving_terms)
        if vocab_cut > 0:
            logger.note_limit(
                "vocab_prompt_budget_tokens",
                max_input_tokens,
                "sampled",
                vocab_cut,
                f"{offered - 1 - vocab_cut} of {offered - 1} vocabulary terms went into the prompt: the "
                f"rest do not fit its {max_input_tokens}-token budget (context window {context_window} "
                "- CONTEXT_RESERVED); raise MAX_MODEL_LEN or use a model with a larger window",
            )

        if BACKEND == "vllm":
            print("=== vLLM guided decoding: JSON schema registered ===")
        else:
            print("=== Compiling JSON Schema State Machine (lmformatenforcer) ===")
            llm_utils._patch_tokenizer_compat()
            llm_utils._patch_lmfe_enum_index()
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            parser = JsonSchemaParser(EnrichmentModel.model_json_schema())
            prefix_function = (
                None if is_gguf else build_transformers_prefix_allowed_tokens_fn(tokenizer, parser)
            )

        prompt_cache = None
        if BACKEND == "transformers" and not is_gguf and REUSE_PROMPT_CACHE:
            print("=== Prefilling the shared prompt once (REUSE_PROMPT_CACHE) ===")
            _t0 = time.monotonic()
            try:
                prompt_cache = build_prompt_cache(
                    model,
                    tokenizer,
                    system_prompt,
                    MODEL_KEY,
                    prefill_chunk_size=PREFILL_CHUNK_SIZE or None,
                )
            except Exception as exc:  # the run goes on as without the option
                print(f"  [WARN] prompt cache not built ({type(exc).__name__}: {exc})")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if prompt_cache is None:
                print("  every line gets the full prefill")
            else:
                n_cached = len(prompt_cache["ids"])
                logger.config["prompt"]["cached_prefix_tokens"] = n_cached
                print(
                    f"  {n_cached:,} prompt tokens prefilled in {time.monotonic() - _t0:.0f} s; "
                    "each line starts from them"
                )
                log_gpu_memory(label="after prompt cache")

        print("=== Pipeline ready ===")

        input_files = collected_inputs
        total_processed = 0
        total_errors = 0
        total_aborted = 0
        # Documents whose pass failed (an inference error, an abort) or raised: each writes
        # nothing, and any of them fails the run (D13, atrium-project#84).
        failed_docs: list = []
        #: doc_id -> the record THIS RUN wrote, as returned by write_document_record() (as in
        #: the batch clients: the scratch dir of --document-json already holds the baseline, so
        #: a glob of it cannot tell "this run wrote this" from "this run was handed this").
        document_records: Dict[str, Path] = {}
        total_input_tokens = 0
        total_output_tokens = 0
        total_inference_seconds = 0.0

        for input_file in tqdm(input_files, desc="Documents", unit="doc", dynamic_ncols=True):
            doc_id = canonical_doc_id(input_file)
            out_file = OUTPUT_DIR / f"{doc_id}_enriched.json"

            if out_file.exists():
                tqdm.write(f"[skip] {input_file.name} — output already exists.")
                logger.log_skip(input_file.name, "already_exists")
                continue

            tqdm.write(f"\nProcessing: {input_file.name} …")

            try:
                if BACKEND == "vllm":
                    enriched_results, doc_stats = process_document_vllm(
                        input_path=input_file,
                        llm_engine=llm_engine,
                        tokenizer=tokenizer,
                        system_prompt=system_prompt,
                        EnrichmentModel=EnrichmentModel,
                        max_input_tokens=max_input_tokens,
                        model_key=MODEL_KEY,
                        batch_size=VLLM_BATCH_SIZE,
                        include_non_text=INCLUDE_NON_TEXT,
                        min_char_count=MIN_CHAR_COUNT,
                        min_char_non_text=MIN_CHAR_NON_TEXT,
                        min_alpha_ratio_non_text=MIN_ALPHA_RATIO_NON_TEXT,
                    )
                else:
                    enriched_results, doc_stats = process_document(
                        input_path=input_file,
                        model=model,
                        tokenizer=tokenizer,
                        parser=parser,
                        prefix_function=prefix_function,
                        system_prompt=system_prompt,
                        EnrichmentModel=EnrichmentModel,
                        max_input_tokens=max_input_tokens,
                        is_gguf=is_gguf,
                        model_key=MODEL_KEY,
                        include_non_text=INCLUDE_NON_TEXT,
                        min_char_count=MIN_CHAR_COUNT,
                        min_char_non_text=MIN_CHAR_NON_TEXT,
                        min_alpha_ratio_non_text=MIN_ALPHA_RATIO_NON_TEXT,
                        prefill_chunk_size=PREFILL_CHUNK_SIZE or None,
                        prompt_cache=prompt_cache,
                    )

                # Always with the IDs: a record written from these results carries every term's
                # concept IDs (atrium-project#84, 13 December); EMIT_CATEGORY_IDS=false drops them
                # from this run's own result file only.
                _attach_category_ids(enriched_results, id_lookup, strip_map, True)

                was_aborted = bool(doc_stats.get("aborted"))
                total_processed += doc_stats["processed"]
                total_errors += doc_stats["skipped_error"]
                if was_aborted:
                    total_aborted += 1
                total_input_tokens += doc_stats.get("total_input_tokens", 0)
                total_output_tokens += doc_stats.get("total_output_tokens", 0)
                total_inference_seconds += doc_stats.get("total_inference_seconds", 0.0)
                if doc_stats.get("narrowed_context"):
                    # (atrium-project#84) llm_utils.process_document rebuilt these prompts with
                    # fewer neighbouring lines to fit the model's input budget: `split`.
                    logger.note_limit(
                        "llm_context_window",
                        context_window,
                        "split",
                        doc_stats["narrowed_context"],
                        "prompt(s) over the model's input budget (context window - MAX_NEW_TOKENS) "
                        "were rebuilt with fewer neighbouring lines; every target line was sent whole",
                    )
                if doc_stats.get("truncated_inputs"):
                    # A target line over the budget even with no context: the note raises
                    # ContentLimitError and the document fails (D13); nothing of it is written.
                    logger.note_limit(
                        "llm_context_window",
                        context_window,
                        "trimmed",
                        doc_stats["truncated_inputs"],
                        "target line(s) longer than the model's input budget with no context",
                    )

                print(
                    f"  processed={doc_stats['processed']}, "
                    f"skipped_filter={doc_stats['skipped_filter']}, "
                    f"errors={doc_stats['skipped_error']}" + (" [ABORTED]" if was_aborted else "")
                )

                # The four outcomes of the batch clients (llm_client_shared.classify_outcome).
                outcome = classify_outcome(enriched_results, doc_stats)
                if outcome == OUTCOME_FAILED:
                    # An incomplete pass writes nothing, results for the other lines included, as
                    # the service answers an error (D13); the abort marker below says why.
                    print(f"  -> nothing written for {input_file.name}: the inference failed")
                    logger.log_skip(
                        input_file.name, "Inference failed; an incomplete document writes nothing."
                    )
                    failed_docs.append(input_file.name)
                elif enriched_results:
                    with open(out_file, "w", encoding="utf-8") as out_f:
                        json.dump(
                            enriched_results
                            if EMIT_CATEGORY_IDS
                            else without_category_ids(enriched_results),
                            out_f,
                            indent=4,
                            ensure_ascii=False,
                        )
                    # The document read (a record as `atrium/document-json`) and the keywords
                    # written, by name and SHA-512.
                    add_document_input(logger, input_file)
                    logger.add_output_files(out_file)
                    print(f"  -> {len(enriched_results)} records → {out_file.name}")
                    logger.log_success("json", count=1)
                    logger.log_document_success()
                elif outcome == OUTCOME_EMPTY:
                    print(
                        f"  -> 0 records: the model located nothing enrichable in {input_file.name}"
                    )
                    logger.log_skip(input_file.name, "No records produced (model located nothing).")
                else:  # OUTCOME_NOT_ASKED
                    print(
                        f"  -> 0 records: nothing in {input_file.name} was sent to the model "
                        f"({doc_stats['skipped_filter']} line(s) dropped by the quality filter)"
                    )
                    logger.log_skip(
                        input_file.name, "No records produced (nothing reached the model)."
                    )

                # The record gets keyword-extract's `enrichment` block for every verdict, an
                # empty one included, and never for a failed pass (the clients' rule).
                if document_json_dir is not None and contributes_document_record(
                    enriched_results, doc_stats
                ):
                    record_path = write_document_record(
                        doc_id,
                        enriched_results,
                        document_json_dir,
                        # entities[].pid resolves against the vocabulary this run read.
                        vocab_dir=os.path.dirname(VOCAB_PATH) or ".",
                        logger=logger,
                        # The record read is named once (above), not again as the baseline.
                        log_input=not same_record(input_file, document_json_dir, doc_id),
                    )
                    if record_path is not None:
                        document_records[doc_id] = Path(record_path)

                if was_aborted:
                    _write_abort_marker(
                        out_file=out_file, stats=doc_stats, reason="10 consecutive inference errors"
                    )
                else:
                    # A marker left by an earlier, failed run of this document would flag the
                    # complete result just written as incomplete.
                    out_file.with_suffix("").with_suffix(".abort.json").unlink(missing_ok=True)

            except Exception as exc:
                print(f"  Critical error on {input_file.name}: {exc}")
                logger.log_skip(input_file.name, str(exc))
                failed_docs.append(input_file.name)

            finally:
                if BACKEND == "transformers" and not is_gguf:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        already_done = sum(1 for s in logger._skipped if s.get("reason") == "already_exists")
        true_failures = len(failed_docs)
        _avg_in = total_input_tokens / total_inference_seconds if total_inference_seconds > 0 else 0
        _avg_out = (
            total_output_tokens / total_inference_seconds if total_inference_seconds > 0 else 0
        )
        print(
            f"\n=== Run complete ===\n"
            f"    lines enriched:          {total_processed}\n"
            f"    inference errors:        {total_errors}\n"
            f"    aborted documents:       {total_aborted}\n"
            f"    files processed:         {len(input_files)}\n"
            f"    skipped (already done):  {already_done}\n"
            f"    failed documents:        {true_failures}\n"
            f"    records written:         {len(document_records)}\n"
            f"    total input tokens:      {total_input_tokens:,}\n"
            f"    total output tokens:     {total_output_tokens:,}\n"
            f"    avg speed:               {_avg_in:.0f} in tok/s, {_avg_out:.0f} out tok/s"
        )
        # A run that exits 1 below says so in its paradata too, not completed (D13): a document
        # failed, or there is no enrichment verdict to hand back as --document-json-out.
        if failed_docs:
            logger.fail(f"{len(failed_docs)} of {len(input_files)} document(s) failed")
        elif document_json_out and not document_records:
            logger.fail("no enrichment verdict to write to --document-json-out")
        logger.finalize(input_total=len(input_files))

        if document_json_out:
            if not document_records:
                print(
                    f"[document] keyword-extract contributed no enrichment verdict, so "
                    f"{document_json_out} was NOT written; the baseline is not this stage's output.",
                    file=sys.stderr,
                )
                sys.exit(1)
            out_path = Path(document_json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(next(iter(document_records.values())), out_path)
            print(f"[document] Record written → {out_path}", flush=True)

        if failed_docs:
            sys.exit(1)


def build_arg_parser():
    import argparse

    # One optional positional, as before (`python llm_run.py [llm_config.txt]`, the `llm`
    # image's CMD); argparse only adds `--help`, which used to be read as a config path.
    parser = argparse.ArgumentParser(
        description="The controlled kind on a model's local weights (vLLM or transformers, GPU): "
        "per line, up to TERMS_PER_LINE terms of the AMČR/TEATER vocabulary, for records "
        "(*.document.json), line tables (CSV) and TEITOK files."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="llm_config.txt",
        help="the run's KEY=VALUE config file (default: llm_config.txt)",
    )
    parser.add_argument(
        "--download",
        nargs="*",
        metavar="MODEL_KEY",
        help="fetch the model files into the Hugging Face cache and exit: the config's "
        "MODEL_KEY, or the keys given. Run it where huggingface.co is reachable.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="one input file, or a folder of them (default: the config's INPUT_DIR)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where <doc_id>_enriched.json goes (default: <OUTPUT_DIR>_<model>)",
    )
    parser.add_argument(
        "--document-json-dir",
        type=Path,
        default=None,
        help="read <doc_id>.document.json from this folder as the baseline and write it back with "
        "keyword-extract's enrichment block; other tools' blocks pass through",
    )
    parser.add_argument(
        "--document-json",
        type=Path,
        default=None,
        help="the baseline record of a one-file run (--input names one file). Default: the input "
        "itself when it is a record",
    )
    parser.add_argument(
        "--document-json-out",
        type=Path,
        default=None,
        help="where a one-file run writes the updated record",
    )
    parser.add_argument(
        "--vocab",
        choices=sorted(VOCAB_VARIANTS),
        help="run over one vocabulary of the comparison (atrium-keyword-extract#2): AMČR alone, TEATER "
        "alone or their union; sets VOCAB_PATH and writes to <OUTPUT_DIR>_<vocab>",
    )
    return parser


if __name__ == "__main__":
    _args = build_arg_parser().parse_args()
    main(
        _args.config,
        download=_args.download,
        input_path=_args.input,
        output_dir=_args.output_dir,
        document_json_dir=_args.document_json_dir,
        document_json=_args.document_json,
        document_json_out=_args.document_json_out,
        vocab=_args.vocab,
    )
