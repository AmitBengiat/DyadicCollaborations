# Dyadic Collaborations

Analysis code for the study of dyadic (pairwise) research collaborations: collaboration
intensity, dyad lifecycle extraction and clustering, advisor (TPFG) detection, and
researcher/field descriptive statistics.

This repository contains **code only**. The input data (an OpenAlex-based co-authorship graph
stored in a local Neo4j instance) and the intermediate outputs (several GB) are not included.

## Layout

| Folder | Contents |
|---|---|
| `Clastring_latest_version/` | Latest dyad lifecycle pipeline: extraction, series building, clustering, RQ analyses and figures |
| `4a/` | Advisor-related analyses (TPFG), no-advisor robustness checks, RQ3 decision-tree models |
| `Analysis_results/` | Lifecycle sweeps, controls and summary tables |
| `clastring/`, `clastring_full/`, `clastring_full_robustness/` | Earlier versions and robustness runs of the lifecycle pipeline |
| `Field_analysis_all/` | Researcher descriptive statistics by field |
| root `*.py` | Collaboration-intensity measurement and distribution analyses |

## Setup

```bash
pip install -r requirements.txt
```

Scripts that query the graph read the connection from the `NEO4J_URI`, `NEO4J_USER` and
`NEO4J_PASSWORD` environment variables (default `bolt://localhost:7687`).
`OPENALEX_MAILTO` can optionally be set for OpenAlex API requests.
