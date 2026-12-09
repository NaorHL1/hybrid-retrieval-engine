# Hybrid Retrieval Engine

Dense + BM25 + RRF + cross-encoder retrieval, measured stage by stage. `retrieval.py` holds the stages, and both `api.py` and `eval/` call them.

## Verify

- Lint, as in CI: `uvx ruff@0.17.6 check --select E9,F63,F7,F82 .`
- Fast, no database or models: `uv run pytest test_retrieval.py eval/test_metrics.py eval/test_gate.py`
- Build the index (needed for everything below): `uv run python ingest.py`
- Full suite with the regression gate, a few minutes on CPU: `uv run pytest`
- Score every stage on the 45 queries: `uv run python -m eval.run`

## Gotchas

- The gate compares against `eval/baseline.json`. If the corpus, queries or settings change, it fails as stale. Refreeze only on purpose with `uv run python -m eval.run --write-baseline`, and review the diff.
- Re-run `ingest.py` whenever a file in `data/` changes.
- Never report a number that does not come from `eval/`. `eval/FINDINGS.md` logs what was measured and what was retracted.
- `benchmark.py` is superseded by `eval/`.

## How we work here

- The repo owner writes the core logic: retrieval stages, fusion, reranking and eval scoring. The agent guides in small steps and reviews.
- The agent writes tests, boilerplate, CI, configuration and docs.
- Every real design choice: give 2 or 3 options with trade-offs, recommend one, wait for the owner's pick, then record it as an ADR in `docs/adr/` (start from `docs/adr/TEMPLATE.md`).
- Core files are write-protected for the agent in `.claude/settings.json`; only the owner lifts that.
- Do not merge pull requests or push to `main`.
- If the `fde-mentor` skill is available, load it before design or implementation work.
