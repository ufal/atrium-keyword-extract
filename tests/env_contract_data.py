"""Repo-local declarations for tests/test_env_contract.py (atrium-project#60).

Never vendored, never in para-drift, never in docs/templates/ruff.toml's [format]
exclude — unlike test_env_contract.py itself, this file's SHAPE is per-repo by
design. See the canonical test's module docstring for the full rationale.
"""

from __future__ import annotations

# Read by shipped code but deliberately absent from .env.example, each with a reason: the batch
# CLIs (keywords.py, the two batch clients, llm_run.py) have their own settings (kw_config.txt,
# llm_config.txt), distinct from the api image's HTTP entrypoint, and the prompt flags are keys of
# the config file, not environment variables.
NOT_PUBLISHED: dict[str, str] = {
    "DECISION_*": "defaults of the offline decision-model client (decision_client.py, vendored from page-classification "
    "for dm_run.py's line mode; #3): DECISION_MODEL_URL, DECISION_MODEL_NAME, DECISION_TIMEOUT_S. Not a service "
    "setting; the server's address stays out of the repository",
    "PARADATA_DIR": "read only by keywords.py, the batch CLI; not reachable from the service entrypoint",
    "HF_TOKEN": "read only by llm_run.py, the batch run on local weights (the `llm` image, built locally), for gated models; service/api.py never imports it",
    "PYTORCH_CUDA_ALLOC_CONF": "PyTorch's own allocator setting, not one of this repo's: llm_utils.py, imported only by llm_run.py (the batch run on local weights), sets expandable segments for the transformers backend and switches them off for vLLM's workers",
    "PROMPT_TEMPLATE": "a key of llm_config.txt (LLM_CONFIG), not an environment variable: prompt_template.py reads it from the config file's dict, for llm_run.py, the two batch clients and the service's controlled kind alike",
    "PROMPT_GEO_GUARDRAIL": "a key of llm_config.txt (LLM_CONFIG), not an environment variable: prompt_template.py reads it from the config file's dict, for llm_run.py, the two batch clients and the service's controlled kind alike",
    "PROMPT_VOCAB_GROUPING": "a key of llm_config.txt (LLM_CONFIG), not an environment variable: prompt_template.py reads it from the config file's dict, for llm_run.py, the two batch clients and the service's controlled kind alike",
    "TERMS_PER_LINE": "a key of llm_config.txt (LLM_CONFIG), not an environment variable: prompt_template.py reads it from the config file's dict, for llm_run.py, the two batch clients and the service's controlled kind alike (3 by default, 1 to 3: AMČR stores up to three terms a line, atrium-project#84; atrium-keyword-extract#2)",
}

# In .env.example but read by no Python in this repo — each with a reason.
CONSUMED_ELSEWHERE: dict[str, str] = {
    "ATRIUM_VERSION": "read only by docker-compose.yaml to pick the image tag; no Python here reads it",
    "ATRIUM_UID": "read only by docker-compose.yaml (`user: ${ATRIUM_UID:-10001}:0`); no Python here reads it",
    "HF_HOME": "read by huggingface_hub itself, set by the Dockerfile and docker-compose.yaml",
}

# service/README.md or .env.example cells whose value is prose rather than a literal
# the code-default resolver can compare against.
PROSE_DEFAULTS: dict[str, str] = {
    "API_JOBS_ROOT": "computed from the repo root at runtime; the .env.example comment gives it in prose, not as a literal",
    "API_KEEP_WORKSPACES": "README describes the default in prose ('unset') rather than repeating the blank literal",
}
