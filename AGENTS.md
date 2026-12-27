# Graphify (local code navigation)

In the Windows development workspace, Graphify is installed in the sibling `.graphify-env` virtual environment. If available, run its CLI from this repository with `& ..\.graphify-env\Scripts\graphify.exe`; otherwise use normal source navigation.

- For codebase investigations, use `def`, `callers`, `callees`, `outline`, or a targeted `query --budget 600 --depth 1` first when the graph is available. Verify relevant source lines before edits or conclusions.
- The local code graph is `graphify-out/graph.json`. Rebuild it after substantial code changes with `& ..\.graphify-env\Scripts\graphify.exe update .`, then optionally `cluster-only . --no-label` for the report. Do not use hosted semantic extraction unless explicitly requested.
- Read `PROJECT_PROGRESS.md`, `PROJECT_FINISH_PLAN.md`, `FINAL_EXPERIMENT_SUMMARY.md` and the relevant experiment artifacts for research decisions and measured results. The code graph does not contain those results or previous chat history.
