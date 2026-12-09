"""keywords.py — Keyword extraction from CoNLL-U, TEITOK, records, line tables and plain text.

The inputs are read by ``kw_inputs.py``, as ``POST /extract_keywords`` reads its ``file`` and
``document_json`` parts (atrium-project#72): a folder may hold nlp-enrich's ``*.conllu`` and
``*.teitok.xml``, ATRIUM records (``*.document.json``), line tables (``*.csv``) and ``*.txt``.
``--per-page`` adds each page's keywords when the input has pages; ``--document-json-out-dir``
writes them into the record's ``keywords`` block, through the service's record writer.

Three extraction backends are supported, selected via ``--method``:

    legacy   Original KER lemma-frequency approach (no extra dependencies).
             Counts NOUN/PROPN/ADJ lemmas (from CoNLL-U, TEITOK, or a record's lemmas);
             score = raw occurrence count.  This is the approach used in the
             original ATRIUM pipeline and requires no external packages beyond
             the standard library.

    yake     YAKE (Yet Another Keyword Extractor) — unsupervised, statistical,
             CPU-only.  Works on reconstructed surface-form text.
             YAKE raw scores are lower-is-better; they are inverted and
             normalised per-document so the output uses a consistent
             "higher = more relevant" convention across all backends.
             Requires:  pip install yake

    keybert  KeyBERT — embedding-based, GPU-accelerated when available.
             Uses a sentence-transformer model to rank candidate n-grams by
             cosine similarity to the document embedding. Optimized for large
             batches and long texts via chunking.
             Score is cosine similarity in [0, 1].
             Requires:  pip install keybert sentence-transformers
             Optional:  pip install torch   (enables CUDA GPU acceleration)

Configuration priority (highest → lowest):
    1. Command-line flags  (e.g. --method yake)
    2. kw_config.txt       ([DEFAULTS] section, looked up next to this script)
    3. Hardcoded fallbacks (defined immediately below the imports)

All three backends produce identical output schemas:
    Master CSV  : document_id, kw-1, score-1, kw-2, score-2, …
    Per-doc CSV : keyword, score   (sorted descending by score)
"""

from __future__ import annotations

import argparse
import configparser
import contextlib
import csv
import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path

_api_util_path = str(Path(__file__).parent / "api_util")
if _api_util_path not in sys.path:
    sys.path.insert(0, _api_util_path)
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from typing import List, Optional, Tuple, Union  # noqa: E402

import kw_inputs  # noqa: E402
import tool_limits  # noqa: E402
from api_util.teitok_read import (  # noqa: E402
    read_teitok_text,
    read_teitok_tokens,
)
from atrium_paradata import FAILED, ParadataLogger  # noqa: E402

# ── type alias ────────────────────────────────────────────────────────────────
# A keyword list is a sequence of (phrase, score) pairs sorted best-first.
Keywords = List[Tuple[str, float]]


class KeywordBackendError(RuntimeError):
    """A method's library or model cannot be loaded: the image or the environment lacks it."""


class KeywordExtractionError(RuntimeError):
    """A method failed while it extracted: the documents it ran over get no keywords, and the call
    or the run fails (atrium-project#84, D13). Until #84 a YAKE or KeyBERT failure gave an empty
    list with a warning, which reads as "this document has no keywords"."""


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration loading
# ═══════════════════════════════════════════════════════════════════════════════

# ── hardcoded fallbacks ───────────────────────────────────────────────────────
DEFAULT_INPUT_DIR = "data_samples/UDP"
DEFAULT_OUTPUT_FILE = "data_samples/keywords_summary_{method}.csv"
DEFAULT_PER_DOC_OUT_DIR = "data_samples/KW_PER_DOC_{METHOD}"
DEFAULT_PER_PAGE_OUT_DIR = "data_samples/KW_PER_PAGE_{METHOD}"
DEFAULT_METHOD = "keybert"
DEFAULT_NUM_KEYWORDS = 20
DEFAULT_LANG = "cs"
DEFAULT_MAX_WORDS = 3
DEFAULT_KEYBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_NO_MMR = False
DEFAULT_DIVERSITY = 0.5
DEFAULT_WORKERS = multiprocessing.cpu_count()  # one worker per logical CPU
DEFAULT_BATCH_SIZE = 16  # For KeyBERT GPU batching

# ── config file override ──────────────────────────────────────────────────────
_config = configparser.ConfigParser()
_config_file = Path(__file__).parent / "kw_config.txt"

if _config_file.exists():
    _config.read(_config_file)
    if "DEFAULTS" in _config:
        _sec = _config["DEFAULTS"]
        DEFAULT_INPUT_DIR = _sec.get("INPUT_DIR", DEFAULT_INPUT_DIR)
        DEFAULT_OUTPUT_FILE = _sec.get("OUTPUT_FILE", DEFAULT_OUTPUT_FILE)
        DEFAULT_PER_DOC_OUT_DIR = _sec.get("PER_DOC_OUT_DIR", DEFAULT_PER_DOC_OUT_DIR)
        DEFAULT_PER_PAGE_OUT_DIR = _sec.get("PER_PAGE_OUT_DIR", DEFAULT_PER_PAGE_OUT_DIR)
        DEFAULT_METHOD = _sec.get("METHOD", DEFAULT_METHOD)
        DEFAULT_LANG = _sec.get("LANG", DEFAULT_LANG)
        DEFAULT_KEYBERT_MODEL = _sec.get("KEYBERT_MODEL", DEFAULT_KEYBERT_MODEL)
        DEFAULT_NUM_KEYWORDS = _sec.getint("NUM_KEYWORDS", DEFAULT_NUM_KEYWORDS)
        DEFAULT_MAX_WORDS = _sec.getint("MAX_WORDS", DEFAULT_MAX_WORDS)
        DEFAULT_NO_MMR = _sec.getboolean("NO_MMR", DEFAULT_NO_MMR)
        DEFAULT_DIVERSITY = _sec.getfloat("DIVERSITY", DEFAULT_DIVERSITY)
        DEFAULT_BATCH_SIZE = _sec.getint("BATCH_SIZE", DEFAULT_BATCH_SIZE)
        _w = _sec.getint("WORKERS", 0)
        if _w > 0:
            DEFAULT_WORKERS = _w


# ═══════════════════════════════════════════════════════════════════════════════
# CoNLL-U reading helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _read_conllu_lines(file_path: str) -> List[str]:
    """A CoNLL-U file's lines. A file that cannot be read, or is not UTF-8, raises
    :class:`KeywordExtractionError` (D13): it used to be read with its bad bytes dropped, or as an
    empty text, which gives no keywords or wrong ones."""
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            return fh.readlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise KeywordExtractionError(f"Could not read the CoNLL-U file {file_path}: {exc}") from exc


def _extract_surface_text_conllu(file_path: str) -> str:
    """Reconstruct a plain-text string from a CoNLL-U file (``kw_inputs.conllu_text``)."""
    return kw_inputs.conllu_text(_read_conllu_lines(file_path))


def _extract_surface_text(file_path: str) -> str:
    """Dispatches to either TEITOK XML or CoNLL-U logic based on extension."""
    if str(file_path).lower().endswith(".teitok.xml"):
        return read_teitok_text(file_path)
    return _extract_surface_text_conllu(file_path)


def _extract_lemmas_conllu(file_path: str) -> list[str]:
    """Extract content-word lemmas from a CoNLL-U file for frequency counting
    (``kw_inputs.conllu_lemmas``)."""
    return kw_inputs.conllu_lemmas(_read_conllu_lines(file_path))


def _extract_lemmas(file_path: str) -> list[str]:
    """Dispatches to either TEITOK XML or CoNLL-U logic based on extension."""
    if str(file_path).lower().endswith(".teitok.xml"):
        return [
            t["lemma"].lower()
            for t in read_teitok_tokens(file_path)
            if t.get("upos") in kw_inputs.KER_POS and (t.get("lemma") or "").isalpha()
        ]
    return _extract_lemmas_conllu(file_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: legacy KER
# ═══════════════════════════════════════════════════════════════════════════════


def _extract_legacy(file_path: str, num_keywords: int, **_) -> Keywords:
    return _legacy_from_lemmas(_extract_lemmas(file_path), num_keywords)


def _legacy_from_lemmas(lemmas: list[str], num_keywords: int) -> Keywords:
    """KER over lemmas already in hand (a CoNLL-U file's, or a record's ``lines[].lemma``)."""
    counts = Counter(lemmas)

    _ADMIN_STOP_LEMMAS = {
        "zpráva",
        "projekt",
        "číslo",
        "datum",
        "rok",
        "strana",
        "tabulka",
        "příloha",
        "text",
        "obsah",
        "kapitola",
        "část",
        "oddíl",
    }

    filtered = []
    # Fetch double the keywords to ensure enough survive the penalty
    for lemma, cnt in counts.most_common(num_keywords * 2):
        score = cnt * 0.3 if lemma in _ADMIN_STOP_LEMMAS else float(cnt)
        filtered.append((lemma, score))

    filtered.sort(key=lambda x: x[1], reverse=True)
    return filtered[:num_keywords]


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: YAKE
# ═══════════════════════════════════════════════════════════════════════════════


def _load_yake():
    try:
        import yake  # type: ignore

        return yake
    except ImportError as exc:
        raise KeywordBackendError(f"YAKE import failed: {exc}\nRun: pip install yake") from exc


def _extract_yake(
    file_path: str, num_keywords: int, lang: str = "cs", max_words: int = 3, **_
) -> Keywords:
    return _yake_from_text(
        _extract_surface_text(file_path), num_keywords, lang, max_words, source=file_path
    )


def _yake_from_text(
    text: str, num_keywords: int, lang: str = "cs", max_words: int = 3, source: str = "text"
) -> Keywords:
    """YAKE over a text in hand."""
    yake = _load_yake()
    if not text:
        return []

    extractor = yake.KeywordExtractor(
        lan=lang,
        n=max_words,
        dedupLim=0.9,
        dedupFunc="seqm",
        windowsSize=1,
        top=num_keywords,
        features=None,
    )
    try:
        raw_kws = extractor.extract_keywords(text)
    except Exception as exc:
        raise KeywordExtractionError(f"YAKE failed on {source}: {exc}") from exc

    inverted = [(kw, 1.0 / (score + 1e-10)) for kw, score in raw_kws]
    if inverted:
        max_inv = max(s for _, s in inverted)
        inverted = [(kw, round(s / max_inv, 6)) for kw, s in inverted]

    return inverted


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: KeyBERT (GPU-accelerated, Batched, Chunked)
# ═══════════════════════════════════════════════════════════════════════════════

_keybert_model_instance: object = None
_keybert_model_name_loaded: Optional[str] = None


def _get_keybert_model(model_name: str):
    global _keybert_model_instance, _keybert_model_name_loaded

    if _keybert_model_instance is not None and _keybert_model_name_loaded == model_name:
        return _keybert_model_instance

    try:
        import torch  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError as exc:
        raise KeywordBackendError(f"PyTorch import failed: {exc}") from exc

    # COMPATIBILITY PATCH 1: Pacify broken torchvision installations
    import sys

    if "torchvision" in sys.modules and not hasattr(sys.modules["torchvision"], "extension"):
        import types

        sys.modules["torchvision"].extension = types.ModuleType("torchvision.extension")
        sys.modules["torchvision"].extension._HAS_OPS = False

    # COMPATIBILITY PATCH 2: 'transformers' lazy loading bypass
    try:
        import transformers

        real_classes = {}
        try:
            from transformers.modeling_utils import PreTrainedModel

            real_classes["PreTrainedModel"] = PreTrainedModel
        except Exception:
            pass
        try:
            from transformers.tokenization_utils import PreTrainedTokenizer

            real_classes["PreTrainedTokenizer"] = PreTrainedTokenizer
        except Exception:
            pass
        try:
            from transformers.configuration_utils import PretrainedConfig

            real_classes["PretrainedConfig"] = PretrainedConfig
        except Exception:
            pass
        try:
            from transformers.models.auto import (
                AutoConfig,
                AutoFeatureExtractor,
                AutoImageProcessor,
                AutoModel,
                AutoProcessor,
                AutoTokenizer,
            )

            real_classes["AutoModel"] = AutoModel
            real_classes["AutoTokenizer"] = AutoTokenizer
            real_classes["AutoProcessor"] = AutoProcessor
            real_classes["AutoConfig"] = AutoConfig
            real_classes["AutoFeatureExtractor"] = AutoFeatureExtractor
            real_classes["AutoImageProcessor"] = AutoImageProcessor
        except Exception:
            pass
        try:
            from transformers.processing_utils import ProcessorMixin

            real_classes["ProcessorMixin"] = ProcessorMixin
        except Exception:
            pass
        try:
            from transformers.feature_extraction_utils import BatchFeature

            real_classes["BatchFeature"] = BatchFeature
        except Exception:
            pass
        try:
            from transformers.trainer import Trainer

            real_classes["Trainer"] = Trainer
        except Exception:
            pass
        try:
            from transformers.training_args import TrainingArguments

            real_classes["TrainingArguments"] = TrainingArguments
        except Exception:
            pass

        class DummyPreTrained:
            pass

        _to_patch = (
            "PreTrainedModel",
            "PreTrainedTokenizer",
            "PretrainedConfig",
            "AutoModel",
            "AutoTokenizer",
            "AutoProcessor",
            "AutoConfig",
            "AutoFeatureExtractor",
            "AutoImageProcessor",
            "ProcessorMixin",
            "BatchFeature",
            "Trainer",
            "TrainingArguments",
        )

        for attr in _to_patch:
            try:
                _ = getattr(transformers, attr)
            except Exception:
                val = real_classes.get(attr, DummyPreTrained)
                setattr(transformers, attr, val)
                if "transformers" in sys.modules:
                    sys.modules["transformers"].__dict__[attr] = val
    except Exception:
        pass

    try:
        from keybert import KeyBERT  # type: ignore
    except ImportError as exc:
        raise KeywordBackendError(
            f"KeyBERT import failed: {exc}\nRun: pip install keybert sentence-transformers"
        ) from exc

    tag = "CUDA" if device == "cuda" else "CPU"
    print(f"[KeyBERT] Loading model '{model_name}' on {tag} …", file=sys.stderr)

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        st_model = SentenceTransformer(model_name, device=device)
        _keybert_model_instance = KeyBERT(model=st_model)
        _keybert_model_name_loaded = model_name
    except Exception as exc:
        raise KeywordBackendError(f"Failed to load KeyBERT model '{model_name}': {exc}") from exc

    return _keybert_model_instance


def keybert_window(kw_model) -> Tuple[object, Optional[int]]:
    """``(tokenizer, max_seq_length)`` of a loaded KeyBERT model's sentence encoder, or
    ``(None, None)`` when it cannot say. A chunk longer than ``max_seq_length`` tokens is split
    again until it fits (``_fit_to_window``; tool_limits.keybert_max_seq_tokens)."""
    encoder = getattr(getattr(kw_model, "model", None), "embedding_model", None)
    window = getattr(encoder, "max_seq_length", None)
    if not isinstance(window, int) or window <= 0:
        return None, None
    return getattr(encoder, "tokenizer", None), window


def _chunk_words(words: List[str], size: int, overlap: int) -> List[str]:
    """Overlapping chunks of ``size`` words, each ``size - overlap`` words after the last
    (at least one), covering every word."""
    return [
        chunk
        for i in range(0, len(words), max(1, size - overlap))
        if (chunk := " ".join(words[i : i + size]))
    ]


def _fit_to_window(
    kw_model, chunks: List[str], chunk_map: List[int]
) -> Tuple[List[str], List[int], int, Optional[int]]:
    """The chunks, each split again until it fits the encoder's token window.

    A chunk longer than the window used to be embedded from its start only, its end cut
    (``trimmed``). Since atrium-project#84 nothing is cut: such a chunk is halved by words
    until every piece fits, the pieces keep the chunk's document, and their keywords are
    merged with the rest (best score wins). Returns ``(chunks, map, re-split chunks,
    window)``; with no tokenizer or window to measure by, the chunks come back unchanged.
    """
    tokenizer, window = keybert_window(kw_model)
    if tokenizer is None or window is None:
        return chunks, chunk_map, 0, window

    def fits(text: str) -> bool:
        # A token covers at most one word here, so a chunk of fewer words than the window
        # (less two for the special tokens) cannot be over it: only the others are tokenised.
        if len(text.split()) <= window - 2:
            return True
        try:
            return len(tokenizer(text)["input_ids"]) <= window
        except Exception:  # a tokenizer that cannot say must not fail the extraction
            return True

    out: List[str] = []
    out_map: List[int] = []
    resplit = 0
    for chunk, doc_idx in zip(chunks, chunk_map, strict=True):
        if fits(chunk):
            out.append(chunk)
            out_map.append(doc_idx)
            continue
        resplit += 1
        pending = [chunk.split()]
        while pending:
            words = pending.pop(0)
            text = " ".join(words)
            if len(words) <= 1 or fits(text):
                out.append(text)
                out_map.append(doc_idx)
            else:
                middle = len(words) // 2
                pending[0:0] = [words[:middle], words[middle:]]
    return out, out_map, resplit, window


def _extract_keybert(
    file_path: Union[str, List[str]],
    num_keywords: int,
    max_words: int = 3,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    use_mmr: bool = True,
    diversity: float = 0.5,
    limit_counts: Optional[dict] = None,
    **_,
) -> Union[Keywords, List[Keywords]]:
    """KeyBERT keywords of one document or a batch.

    A document longer than ``KEYBERT_CHUNK_WORDS`` words is embedded in chunks that overlap
    by ``KEYBERT_CHUNK_OVERLAP`` words and its keywords merged (best score wins). With
    *limit_counts* (a dict), adds how many documents were chunked (``"split"``) and how
    many chunks were split again to fit the encoder's token window (``"window_split"``, and
    ``"window"``) — the limits that shaped the result (atrium-project#53, #84).
    """
    is_batch = isinstance(file_path, list)
    paths = file_path if is_batch else [file_path]
    results = _keybert_from_texts(
        [_extract_surface_text(p) for p in paths],
        num_keywords,
        max_words=max_words,
        keybert_model=keybert_model,
        use_mmr=use_mmr,
        diversity=diversity,
        limit_counts=limit_counts,
    )
    return results if is_batch else results[0]


def _keybert_from_texts(
    all_texts: List[str],
    num_keywords: int,
    max_words: int = 3,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    use_mmr: bool = True,
    diversity: float = 0.5,
    limit_counts: Optional[dict] = None,
) -> List[Keywords]:
    """KeyBERT keywords of each text of a batch, in order (an empty text gives ``[]``)."""
    paths = all_texts
    texts = []
    valid_indices = []
    for i, t in enumerate(all_texts):
        if t:
            texts.append(t)
            valid_indices.append(i)

    if not texts:
        return [[] for _ in paths]

    kw_model = _get_keybert_model(keybert_model)

    # Settings since atrium-project#53 (tool_limits.py); they were the literals 400 and 50.
    chunk_size = tool_limits.KEYBERT_CHUNK_WORDS.get()
    overlap = tool_limits.KEYBERT_CHUNK_OVERLAP.get()
    all_chunks = []
    doc_chunk_map = []
    chunked_docs = 0

    for doc_idx, text in enumerate(texts):
        words = text.split()
        if len(words) > chunk_size:
            chunked_docs += 1
            for chunk in _chunk_words(words, chunk_size, overlap):
                all_chunks.append(chunk)
                doc_chunk_map.append(doc_idx)
        else:
            all_chunks.append(text)
            doc_chunk_map.append(doc_idx)

    all_chunks, doc_chunk_map, resplit, window = _fit_to_window(kw_model, all_chunks, doc_chunk_map)
    if limit_counts is not None:
        limit_counts["split"] = limit_counts.get("split", 0) + chunked_docs
        limit_counts["window_split"] = limit_counts.get("window_split", 0) + resplit
        if window is not None:
            limit_counts["window"] = window

    try:
        results = kw_model.extract_keywords(
            all_chunks,
            keyphrase_ngram_range=(1, max_words),
            stop_words=None,
            use_mmr=use_mmr,
            diversity=diversity,
            top_n=num_keywords,
        )

        if isinstance(results, list) and len(results) > 0 and isinstance(results[0], tuple):
            results = [results]

        doc_keyword_scores = [{} for _ in range(len(texts))]
        for chunk_idx, chunk_res in enumerate(results):
            doc_idx = doc_chunk_map[chunk_idx]
            target_dict = doc_keyword_scores[doc_idx]
            for kw, score in chunk_res:
                if kw not in target_dict or score > target_dict[kw]:
                    target_dict[kw] = score

        final_valid_results = []
        for kw_scores in doc_keyword_scores:
            sorted_kws = sorted(kw_scores.items(), key=lambda x: x[1], reverse=True)[:num_keywords]
            final_valid_results.append([(kw, round(float(s), 6)) for kw, s in sorted_kws])

        full_results = []
        valid_ptr = 0
        for i in range(len(paths)):
            if i in valid_indices:
                full_results.append(final_valid_results[valid_ptr])
                valid_ptr += 1
            else:
                full_results.append([])

        return full_results

    except Exception as exc:
        raise KeywordExtractionError(
            f"KeyBERT failed on a batch of {len(texts)} text(s): {exc}"
        ) from exc


# ═══════════════════════════════════════════════════════════════════════════════
# Backend registry and public dispatcher
# ═══════════════════════════════════════════════════════════════════════════════

_BACKENDS: dict = {
    "legacy": _extract_legacy,
    "yake": _extract_yake,
    "keybert": _extract_keybert,
}

#: The licensed components each method runs (`para_config.txt`), logged into the run's paradata by
#: the command line and by the service alike (atrium-project#72): KeyBERT's embedding model weights
#: are a component of their own.
BACKEND_COMPONENTS: dict = {
    "legacy": ("ker",),
    "yake": ("yake",),
    "keybert": ("keybert", "sentence_transformers", "keybert_model"),
}


def extract_keywords(
    file_path: Union[str, List[str]],
    method: str,
    num_keywords: int,
    **kwargs,
) -> Union[Keywords, List[Keywords]]:
    fn = _BACKENDS.get(method)
    if fn is None:
        raise ValueError(f"Unknown method '{method}'. Choose from: {', '.join(_BACKENDS)}")

    if isinstance(file_path, list):
        if method == "keybert":
            return fn(file_path, num_keywords, **kwargs)
        else:
            return [fn(p, num_keywords, **kwargs) for p in file_path]
    return fn(file_path, num_keywords, **kwargs)


def statistical_settings(
    method: str,
    num_keywords: int,
    lang: str = DEFAULT_LANG,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    use_mmr: bool = not DEFAULT_NO_MMR,
    diversity: float = DEFAULT_DIVERSITY,
    per_page: bool = True,
) -> dict:
    """What shaped a statistical extraction, as the paradata record it: one builder for the command
    line and the service (atrium-project#84), so a batch run and an ``/extract_keywords`` call record
    the same settings under the same keys, in ``config`` and in ``parameters``."""
    settings = {
        "kind": "statistical",
        "method": method,
        "lang": lang,
        "max_words": max_words,
        "num_keywords": num_keywords,
        "per_page": bool(per_page),
    }
    if method == "keybert":
        settings.update(
            {"keybert_model": keybert_model, "mmr": bool(use_mmr), "diversity": diversity}
        )
    return settings


#: The message of a KER run over an input without lemmas, the same on both sides.
KER_NEEDS_LEMMAS = (
    "The legacy (KER) method counts lemmas, and the input has none: send nlp-enrich's CoNLL-U or "
    "TEITOK file, a record with `lines[].lemma` and `lines[].upos`, or use another method."
)


def extract_from_texts(
    texts: List[str],
    method: str,
    num_keywords: int,
    *,
    lemmas: Optional[List[List[str]]] = None,
    lang: str = DEFAULT_LANG,
    max_words: int = DEFAULT_MAX_WORDS,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    use_mmr: bool = not DEFAULT_NO_MMR,
    diversity: float = DEFAULT_DIVERSITY,
    limit_counts: Optional[dict] = None,
) -> List[Keywords]:
    """Keywords of each text of a batch, by ``method`` (``keybert``, ``yake`` or ``legacy``).

    The service's entry point (``service/api.py``): the same three backends as the file-based
    :func:`extract_keywords`, over texts in hand — a record's lines joined per document or per
    page. ``legacy`` (KER) counts content-word lemmas, so it takes ``lemmas`` (one list per
    text, e.g. a record's ``lines[].lemma`` of the nouns, proper nouns and adjectives).
    """
    if method not in _BACKENDS:
        raise ValueError(f"Unknown method '{method}'. Choose from: {', '.join(_BACKENDS)}")
    if method == "legacy":
        if lemmas is None or len(lemmas) != len(texts):
            raise ValueError("the legacy (KER) method counts lemmas: pass one list per text")
        return [_legacy_from_lemmas(per_text, num_keywords) for per_text in lemmas]
    if method == "yake":
        return [_yake_from_text(t, num_keywords, lang, max_words) for t in texts]
    return _keybert_from_texts(
        texts,
        num_keywords,
        max_words=max_words,
        keybert_model=keybert_model,
        use_mmr=use_mmr,
        diversity=diversity,
        limit_counts=limit_counts,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Worker
# ═══════════════════════════════════════════════════════════════════════════════


def _read_input(path: str) -> "kw_inputs.Document":
    """One input as a document. One without text raises ``kw_inputs.NoText`` (a ``ValueError``): the
    document fails with the message the service's 422 gives, instead of an empty row
    (atrium-project#84, D13)."""
    return kw_inputs.read_document(path)


def _write_rows(out_csv: Path, header: List[str], rows: list) -> None:
    """Write one keywords table. One that cannot be written raises ``OSError``: the document fails
    (D13). It used to print a warning, and the document counted as processed without its table."""
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _process_document_task(task: tuple) -> Tuple[List[dict], dict, List[Tuple[str, str]]]:
    """One task in a worker process: its documents' keywords (and their pages' with a per-page
    directory), the limit counts (``extract_from_texts``) the parent records in the paradata
    (atrium-project#53), and the inputs that could not be read, with the reason."""
    (
        file_paths,
        method,
        num_keywords,
        indiv_out_dir,
        lang,
        max_words,
        keybert_model,
        use_mmr,
        diversity,
        per_page_dir,
    ) = task

    paths = file_paths if isinstance(file_paths, list) else [file_paths]
    docs: List[Tuple[str, kw_inputs.Document]] = []
    failed: List[Tuple[str, str]] = []
    for path in paths:
        try:
            doc = _read_input(path)
        except ValueError as exc:
            failed.append((path, str(exc)))
            continue
        if method == "legacy" and not doc.lemmas:
            # KER over an input without lemmas fails that document, as the service refuses the call
            # (422): an empty keywords block would read as "no keywords" (atrium-project#84, D13).
            failed.append((path, KER_NEEDS_LEMMAS))
            continue
        docs.append((path, doc))

    # One batch over every text: each document's, then its pages' (keybert embeds them together).
    texts: List[str] = []
    lemmas: List[List[str]] = []
    spans: List[Tuple[int, int]] = []
    for _path, doc in docs:
        start = len(texts)
        texts.append(doc.text)
        lemmas.append(doc.lemmas)
        if per_page_dir:
            texts.extend(page["text"] for page in doc.pages)
            lemmas.extend(page["lemmas"] for page in doc.pages)
        spans.append((start, len(texts)))

    limit_counts: dict = {}
    results = (
        extract_from_texts(
            texts,
            method,
            num_keywords,
            lemmas=lemmas if method == "legacy" else None,
            lang=lang,
            max_words=max_words,
            keybert_model=keybert_model,
            use_mmr=use_mmr,
            diversity=diversity,
            limit_counts=limit_counts,
        )
        if texts
        else []
    )

    output = []
    for (path, doc), (start, end) in zip(docs, spans, strict=True):
        keywords = results[start]
        pages = [
            (page["page"], found)
            for page, found in zip(doc.pages, results[start + 1 : end], strict=False)
        ]
        tables = []
        if keywords and indiv_out_dir:
            tables.append(
                (Path(indiv_out_dir) / f"{doc.doc_id}_keywords.csv", ["keyword", "score"], keywords)
            )
        if pages and per_page_dir:
            tables.append(
                (
                    Path(per_page_dir) / f"{doc.doc_id}_keywords.csv",
                    ["page", "keyword", "score"],
                    [(page, phrase, score) for page, found in pages for phrase, score in found],
                )
            )
        written: List[Path] = []
        try:
            for out_csv, header, rows in tables:
                written.append(out_csv)
                _write_rows(out_csv, header, rows)
        except OSError as exc:
            # A table that cannot be written fails the document, and none of its tables is kept:
            # nothing partial (D13). The reason names the table by its file name, not its path.
            for table in written:
                if table.is_file():
                    with contextlib.suppress(OSError):
                        table.unlink()
            failed.append((path, f"could not write {written[-1].name}: {exc.strerror or exc}"))
            continue
        output.append(
            {"path": str(path), "doc_id": doc.doc_id, "keywords": keywords, "pages": pages}
        )

    return output, limit_counts, failed


def write_keywords_record(
    result: dict, method: str, out_dir: Path, baseline_dir: Optional[str], logger: ParadataLogger
) -> Optional[Path]:
    """The document's record with its ``keywords`` block, written into ``out_dir`` through the
    service's writer (``llm_client_shared.write_document_record``). The baseline is the input
    itself when it is a record, else ``<baseline_dir>/<doc_id>.document.json`` when there is one;
    without one the record holds this tool's part only (rule 3)."""
    import json

    import llm_client_shared as llm
    from atrium_document import FILE_SUFFIX

    source = Path(result["path"])
    if kw_inputs.input_kind(source.name) == "record":
        stem = kw_inputs.record_stem(json.loads(source.read_text(encoding="utf-8-sig")))
        baseline: Optional[Path] = source
    else:
        stem = result["doc_id"]
        baseline = Path(baseline_dir) / f"{stem}{FILE_SUFFIX}" if baseline_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{stem}{FILE_SUFFIX}"
    if baseline is not None and baseline.is_file() and baseline.resolve() != target.resolve():
        shutil.copyfile(baseline, target)
    block = {
        "document": kw_inputs.keyword_entries(method, result["keywords"]),
        "pages": [
            {"page": page, "keywords": kw_inputs.keyword_entries(method, found)}
            for page, found in result["pages"]
        ],
    }
    # The record read is named once, as the input (main), not again as the baseline it was copied to.
    return llm.write_document_record(
        stem,
        None,
        out_dir,
        keywords=block,
        logger=logger,
        log_input=not llm.same_record(source, out_dir, stem),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# CSV output helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _write_csv_row(output_file: str, doc_id: str, keywords: Keywords, num_keywords: int) -> None:
    row: list = [doc_id]
    for i in range(num_keywords):
        if i < len(keywords):
            kw, score = keywords[i]
            row.extend([kw, score])
        else:
            row.extend(["", ""])
    with open(output_file, "a", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerow(row)


def _sort_csv_file(file_path: str) -> None:
    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(file_path)
        df.sort_values(by=df.columns[0], inplace=True)
        df.to_csv(file_path, index=False)
        return
    except ImportError:
        pass

    if os.name == "posix" and shutil.which("sort"):
        tmp = file_path + ".tmp"
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                header = fh.readline()
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(header)
            subprocess.run(
                f"tail -n +2 '{file_path}' | sort -t ',' -k1 >> '{tmp}'", shell=True, check=True
            )
            shutil.move(tmp, file_path)
            return
        except Exception as exc:
            print(f"[Warning] POSIX sort failed: {exc}. Using in-memory sort.", file=sys.stderr)
            if os.path.exists(tmp):
                os.remove(tmp)

    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            rows = sorted(reader, key=lambda r: r[0])
        with open(file_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    except Exception as exc:
        print(f"[Error] Could not sort {file_path}: {exc}", file=sys.stderr)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════


def _note_keybert_limits(logger: ParadataLogger, counts: dict) -> None:
    """Record the KeyBERT limits that shaped the keywords (paradata ``limits``, #53): both split."""
    if counts.get("split"):
        logger.note_limit(
            "keybert_chunk_words",
            tool_limits.KEYBERT_CHUNK_WORDS.get(),
            "split",
            counts["split"],
            "document(s) longer than KEYBERT_CHUNK_WORDS were embedded in overlapping chunks "
            "and their keywords merged",
        )
    if counts.get("window_split"):
        window = counts.get("window")
        logger.note_limit(
            "keybert_max_seq_tokens",
            window,
            "split",
            counts["window_split"],
            f"chunk(s) longer than the KeyBERT encoder's {window}-token window were split again "
            "until each piece fit, and their keywords merged",
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract keywords from CoNLL-U, TEITOK, ATRIUM records (*.document.json), line tables "
            "(.csv) and plain text (.txt).\n"
            "Backends: 'yake', 'keybert' (supports CUDA batch chunking), 'legacy'.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("-i", "--input_dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("-o", "--output_file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("-d", "--per_doc_out_dir", default=DEFAULT_PER_DOC_OUT_DIR)
    parser.add_argument(
        "--per-page",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also extract each page's keywords, for inputs with pages (records, TEITOK, line "
        "tables, text with form feeds), as the service's per_page does; on by default, as there "
        "(--no-per-page to skip)",
    )
    parser.add_argument("-p", "--per_page_out_dir", default=DEFAULT_PER_PAGE_OUT_DIR)
    parser.add_argument(
        "--document-json-dir",
        default=None,
        help="baselines (<doc_id>.document.json) for inputs that are not records themselves",
    )
    parser.add_argument(
        "--document-json-out-dir",
        default=None,
        help="write each document's record with its keywords block here (atrium-project#73)",
    )
    parser.add_argument(
        "--paradata-dir",
        default=None,
        help="Directory for paradata logs. Overrides config PARADATA_DIR.",
    )
    parser.add_argument("-m", "--method", default=DEFAULT_METHOD, choices=list(_BACKENDS))
    parser.add_argument("-n", "--num_keywords", type=int, default=DEFAULT_NUM_KEYWORDS)
    parser.add_argument("-l", "--lang", default=DEFAULT_LANG)
    parser.add_argument("-w", "--max_words", type=int, default=DEFAULT_MAX_WORDS)

    keybert_group = parser.add_argument_group("KeyBERT options")
    keybert_group.add_argument(
        "--keybert-model", dest="keybert_model", default=DEFAULT_KEYBERT_MODEL
    )
    keybert_group.add_argument("--no-mmr", action="store_true", default=DEFAULT_NO_MMR)
    keybert_group.add_argument("--diversity", type=float, default=DEFAULT_DIVERSITY)
    keybert_group.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Max docs per KeyBERT batch. (default: %(default)s)",
    )

    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    args = parser.parse_args(argv)

    # Dynamic substitution for output paths based on chosen method
    suffix_l = {"legacy": "l", "yake": "y", "keybert": "kb"}.get(args.method, args.method)
    suffix_u = {"legacy": "L", "yake": "Y", "keybert": "KB"}.get(args.method, args.method.upper())

    if isinstance(args.output_file, str):
        args.output_file = args.output_file.replace("{method}", suffix_l).replace(
            "{METHOD}", suffix_u
        )
    if isinstance(args.per_doc_out_dir, str):
        args.per_doc_out_dir = args.per_doc_out_dir.replace("{method}", suffix_l).replace(
            "{METHOD}", suffix_u
        )
    if isinstance(args.per_page_out_dir, str):
        args.per_page_out_dir = args.per_page_out_dir.replace("{method}", suffix_l).replace(
            "{METHOD}", suffix_u
        )

    paradata_dir = (
        args.paradata_dir
        or os.environ.get("PARADATA_DIR")
        or str(Path(args.input_dir).parent / "paradata")
    )

    if args.method == "keybert":
        try:
            import torch  # type: ignore

            if torch.cuda.is_available() and args.workers > 1:
                print(
                    "[KeyBERT] GPU detected: forcing --workers 1 to avoid CUDA context conflicts. Relegating to Batch Mode.",
                    file=sys.stderr,
                )
                args.workers = 1
        except ImportError:
            pass

        try:
            _get_keybert_model(args.keybert_model)
        except KeywordBackendError as e:
            print(f"KeyBERT preflight failed: {e}", file=sys.stderr)
            sys.exit(4)

    input_path = Path(args.input_dir)
    indiv_out_dir = Path(args.per_doc_out_dir)
    indiv_out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.is_dir():
        print(f"[Error] Input directory not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    header = ["document_id"]
    for i in range(1, args.num_keywords + 1):
        header.extend([f"kw-{i}", f"score-{i}"])
    with open(args.output_file, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerow(header)

    def _head(p: Path) -> bytes:
        return p.read_bytes()[:4096] if p.suffix.lower() == ".xml" else b""

    all_files = sorted(
        p for p in input_path.iterdir() if p.is_file() and kw_inputs.input_kind(p.name, _head(p))
    )
    per_page_dir = ""
    if args.per_page:
        Path(args.per_page_out_dir).mkdir(parents=True, exist_ok=True)
        per_page_dir = str(args.per_page_out_dir)
    BATCH_SIZE = args.batch_size if args.method == "keybert" else 1

    tasks = []
    for i in range(0, len(all_files), BATCH_SIZE):
        batch_files = [str(p) for p in all_files[i : i + BATCH_SIZE]]

        if BATCH_SIZE == 1:
            batch_files = batch_files[0]

        tasks.append(
            (
                batch_files,
                args.method,
                args.num_keywords,
                str(indiv_out_dir),
                args.lang,
                args.max_words,
                args.keybert_model,
                not args.no_mmr,
                args.diversity,
                per_page_dir,
            )
        )

    # keyword-extract's own program id: these runs were logged as nlp-enrich's (atrium-project#72).
    # Settings only (atrium-project#84 decision 1(c)): the documents read and the CSVs written are
    # input and output entries by file name and SHA-512; the KeyBERT model is a Hugging Face id.
    settings = statistical_settings(
        args.method,
        args.num_keywords,
        args.lang,
        max_words=args.max_words,
        keybert_model=args.keybert_model,
        use_mmr=not args.no_mmr,
        diversity=args.diversity,
        per_page=bool(per_page_dir),
    )
    _logger = ParadataLogger(
        program="keyword-extract",
        config={
            "script": "keywords",
            **settings,
            # How the batch is cut for the GPU: the command line's own, it changes no keyword.
            **({"batch_size": args.batch_size} if args.method == "keybert" else {}),
        },
        paradata_dir=str(paradata_dir),
        output_types=["csv_per_doc", "csv_summary_row", "csv_per_page", "document_json"],
        # para_config.txt beside this file, as the service finds it: read from the working directory,
        # a run started elsewhere recorded version "unknown" and UNKNOWN licences.
        config_dir=str(Path(__file__).resolve().parent),
    )

    # What shaped the keywords, as the service records them (`parameters`, paradata 3.0).
    for _key, _value in settings.items():
        _logger.set_parameter(_key, _value)
    for _comp in BACKEND_COMPONENTS.get(args.method, ()):
        _logger.log_component(_comp)

    print(
        f"--- Keyword Extraction | method={args.method} | {len(all_files)} documents | workers={args.workers} ---"
    )

    processed_count = 0
    failures: List[str] = []
    limit_counts: dict = {}
    try:
        mp_context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_context) as executor:
            futures = {executor.submit(_process_document_task, t): t[0] for t in tasks}

            for future in as_completed(futures):
                batch_paths = futures[future]
                try:
                    batch_results, counts, failed = future.result()
                    for name in ("split", "window_split"):
                        limit_counts[name] = limit_counts.get(name, 0) + counts.get(name, 0)
                    if "window" in counts:
                        limit_counts["window"] = counts["window"]
                    for path, reason in failed:
                        print(f"[Error] {path}: {reason}", file=sys.stderr)
                        _logger.log_skip(str(path), reason)
                        failures.append(str(path))
                    for result in batch_results:
                        # One document's outputs at a time: a record that fails costs that document
                        # only, never the rest of its batch (atrium-project#72).
                        try:
                            _write_csv_row(
                                args.output_file,
                                result["doc_id"],
                                result["keywords"],
                                args.num_keywords,
                            )
                            processed_count += 1
                            # A record is named once, as `atrium/document-json` (atrium-project#84).
                            import llm_client_shared as llm

                            llm.add_document_input(_logger, result["path"])
                            _logger.add_output_files(
                                *[
                                    p
                                    for p in (
                                        Path(args.per_doc_out_dir)
                                        / f"{result['doc_id']}_keywords.csv",
                                        Path(per_page_dir) / f"{result['doc_id']}_keywords.csv"
                                        if per_page_dir
                                        else None,
                                    )
                                    if p is not None and p.is_file()
                                ]
                            )
                            _logger.log_success("csv_per_doc", count=1)
                            _logger.log_success("csv_summary_row", count=1)
                            if result["pages"]:
                                _logger.log_success("csv_per_page", count=1)
                            if args.document_json_out_dir:
                                written = write_keywords_record(
                                    result,
                                    args.method,
                                    Path(args.document_json_out_dir),
                                    args.document_json_dir,
                                    _logger,
                                )
                                if written:
                                    _logger.log_success("document_json", count=1)
                        except Exception as exc:
                            print(f"[Error] {result['path']}: {exc}", file=sys.stderr)
                            _logger.log_skip(result["path"], str(exc))
                            failures.append(str(result["path"]))

                    print(f"  Processed {processed_count}/{len(all_files)} …")
                except Exception as exc:
                    print(f"[Error] Task containing '{batch_paths}' failed: {exc}", file=sys.stderr)
                    if isinstance(batch_paths, list):
                        for p in batch_paths:
                            _logger.log_skip(str(p), str(exc))
                            failures.append(str(p))
                    else:
                        _logger.log_skip(str(batch_paths), str(exc))
                        failures.append(str(batch_paths))
    except BaseException as exc:
        _logger.fail(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if Path(args.output_file).is_file():
            # Sorted before it is recorded, so the paradata name the table as it is stored.
            # With several workers the rows arrive in any order; the sort came after its SHA-512.
            print("--- Sorting master results … ---")
            _sort_csv_file(args.output_file)
            _logger.add_output_files(args.output_file)
        _note_keybert_limits(_logger, limit_counts)
        if failures and _logger.action_status != FAILED:
            # The run exits 1 below: its paradata say failed, not completed (D13).
            _logger.fail(f"{len(failures)} of {len(all_files)} document(s) failed")
        _logger.finalize(input_total=len(all_files))

    print(
        f"--- Done. {processed_count}/{len(all_files)} documents processed. Output: {args.output_file} ---"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
