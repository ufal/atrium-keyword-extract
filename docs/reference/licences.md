# Licences

The code is **MIT**. Each run lists the components it used in its paradata `components`, each with its own licence or
terms, as declared in [`para_config.txt`](../../para_config.txt). **None of them is the licence of the keywords.** No
licence of an output is computed: neither the paradata nor the record has a `license` field, and the rights in an
output follow the source document. They are stated by whoever holds them, for the AMČR pilot by AMČR
([Licences and paradata](https://ufal.github.io/atrium-project/ecosystem/licences/)).

| Component                                                   | Licence          | When                                                                         |
|-------------------------------------------------------------|------------------|------------------------------------------------------------------------------|
| the legacy method (lemma frequency; this repository's code) | MIT              | `method=legacy`                                                              |
| KeyBERT, sentence-transformers, the embedding model         | MIT / Apache-2.0 | `method=keybert`                                                             |
| **YAKE**                                                    | **AGPL-3.0**     | `method=yake`: a run that uses it lists it                                   |
| AMČR and TEATER vocabularies                                | CC0              | the vocabulary build, the controlled kind                                    |

The language model of the controlled kind has no row. Its terms depend on the model a deployment chooses
(`OPENROUTER_MODEL`, `OLLAMA_MODEL`, or `MODEL_KEY` for `llm_run.py`, which loads the weights itself: the model card
on the Hugging Face Hub gives their licence, and gated models need its terms accepted), and every run records that
model's id in its paradata. vLLM, PyTorch and transformers (`requirements_llm.txt`) run the model and are Apache-2.0
or BSD-3-Clause; they shape no output's rights. The source document's own licence applies to its text.

**YAKE.** The package's PyPI metadata says LGPLv3. The `LICENSE` file it ships (yake 0.7.3) is the GNU AGPL-3.0, with a
commercial licence available from INESC TEC. The declaration follows the `LICENSE` file.

**The legacy method and KER.** `method=legacy` counts the noun, proper-noun and adjective lemmas of a text. It is
named after ÚFAL's keyword extractor KER (Libovický, 2016, [LINDAT](http://hdl.handle.net/11234/1-1650)), which
weights lemmas by tf-idf. The method here does not weight by document frequency and uses none of KER's code. The two
IDF tables in `ker_data/` come from KER's LINDAT release. No shipped code reads them, and they are not in the images
(`.dockerignore`).
