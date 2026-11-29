# Parked features

One part of keyword-extract is parked during the AMČR pilot: the offline tools that prepare decision models over the
content vocabulary (`dm_run.py`, with the client `decision_client.py`). They are kept, tested and described here, but
they are not part of the pipeline or the service. What the pipeline runs is in the [README](../../README.md) and
[usage](../usage.md).

## Decision models, offline

Parked during the AMČR pilot: not part of the pipeline or the service.

`dm_run.py` prepares decision models for
[atrium-keyword-extract#3](https://github.com/ufal/atrium-keyword-extract/issues/3)
([atrium-project#83](https://github.com/ufal/atrium-project/issues/83)). A decision model reads a state, such as a
text, and questions with fixed options, and returns a probability for every option; it writes no text. The tool is
offline and experimental: the service does not run it, no image's entry point reaches it, and nothing it finds
reaches the record. Run it from the repository root, set up as in [usage](../usage.md#set-it-up).

**Content, never form.** This repository reads text and never an image, so a decision model here decides what a
document is about: a term of the vocabulary, or meta-text. What a document is (a report, a photograph, a plan, a
map: its form) is read from page images, by atrium-digital-convert and atrium-page-classification, and AMČR's form
lists (`dokument_typ` and the other `dokument_*` lists) are not in the vocabulary. The document type this tool
asked from text until 2026-11-09 (`--doc-type`) is therefore gone.

### The descent tree: `--dump-tree`

A decision model cannot take the whole vocabulary at once (4,689 terms in the tree; a choice takes at most 255
options), so the planned line mode walks down it, one choice a step: is the line content at all, which facet, the
geographic gate, which group, then down the terms' own tree. Every step also offers `none_of_these`, so an answer is
always a vocabulary term or unresolved. `--dump-tree OUT` builds that tree and writes it as a question set; the
line mode itself (`--lines`) is not written yet and exits 2.

```bash
python3 dm_run.py --dump-tree /tmp/vocabulary_descent.v1.json
```

The tree is built from files the vocabulary build already writes (`data_samples/vocab/union_nested.json`,
`specificity_pairs.csv`, `amcr_flat.json`, `data_samples/taxonomy_config.json`) and from the prompt's blocks and
settings (`prompts/system_prompt.txt`, `llm_config.txt`). The file follows
[decisions/question_set.schema.json](../../decisions/question_set.schema.json): its sources, each input by its
repository path and SHA-512; one view, `line`, with the fixed state and the two gates (L0, whether the line is
content; L1g, the geographic gate) as sent; the wording of the levels a descent generates from the nodes
(`templates`); and the tree: every node with its AMČR and TEATER ids, the form terms withheld and the statistics.
The view's digest is the SHA-512 of all of it. Nothing in the file says when it was made, so the same inputs give
the same file. The command prints the digest and the statistics. The file is not committed (about 1.7 MB); a run is
to name it in its paradata by file name and SHA-512. How a term's parent is chosen, and how a node with too many
options is split, is in the module's docstring.

**The answers.** [decisions/answers.schema.json](../../decisions/answers.schema.json) fixes what the line mode is to
write, one JSON Lines document per record
([an example](../../decisions/examples/vocabulary_descent.v1.line.answers.json)): the document by its `doc_id`, with
its original's file name and SHA-512 when the record has them; each line by the record's key, `page` and `line`;
and its descent: the outcome (`term`, `meta_text` or `unresolved`), for a term its node and its ids as
`enrichment.items[].teater_category_ids` carries them, the path's probability, and every step with the model's
probabilities. Nothing about the run: the model, where it ran, the beam and the files read belong to the run's
paradata.

**Form terms are withheld.** A few TEATER terms inside content facets name a kind of record rather than what a
document is about: the documentation (`dokumentace` and its kinds: fotografická and kresebná dokumentace,
archeologická mapa, videozáznam …), the site report (`nálezová správa`), `fotografie`, `kresba`, the kinds of map
(`stará`, `katastrální`, `geologická` … `mapa`) and the remote-sensing products (`ortofotomapa`, `satelitní snímek`,
`digitální model terénu`). A line naming one is mostly a caption or a reference to the archive's own documentation,
so these terms, 14 TEATER ids in `dm_run.FORM_TERMS`, are left out of the tree with everything below them, 22 nodes
in all; the tree lists them under `withheld_form`. They stay in the vocabulary and in the generative prompt. Scripts
(`písmo`), written artefacts (`písemnost`) and the aerial methods (`letecké snímkování`) stay: a line names them
as content.
