# Data

## Processed data

Per-cell JSONLs and aggregated results for all five models are available at <https://doi.org/10.5281/zenodo.20082164> (74.9 MB). To reproduce the paper's figures and tables without a GPU, see [README.md](README.md#reproducing-the-paper-from-the-released-data-no-gpu).

## Raw generation outputs

The records below contain generated text (`.txt`) and probability arrays (`.npy`) for AIME 2025, Brumo 2025, FrontierScience-Olympiad, and HMMT Feb 2026. Download files directly from the DOI links, or use the script arguments with [utils/prepare_raw_data.py](utils/prepare_raw_data.py).

| Model | Contents | Script argument | Download | Uncompressed | DOI |
| --- | --- | --- | ---: | ---: | --- |
| GPT-OSS-120B | Initial samples and regenerations | `gpt-oss-120b` | 6.07 GB | ≈13.51 GB | <https://doi.org/10.5281/zenodo.23968946> |
| GPT-OSS-20B | Initial samples and regenerations | `gpt-oss-20b` | 20.92 GB | ≈43.66 GB | <https://doi.org/10.5281/zenodo.23968956> |
| GPT-OSS-20B | Marker-based regenerations | `gpt-oss-20b-markers` | 11.37 GB | ≈23.69 GB | <https://doi.org/10.5281/zenodo.23968954> |
| GPT-OSS-20B | Truncation sensitivity | `gpt-oss-20b-tau-sensitivity` | 41.39 GB | ≈86.07 GB | <https://doi.org/10.5281/zenodo.23968958> |
| Nemotron2-9B | Initial samples and regenerations | `nemotron2-9b` | 15.56 GB | ≈32.83 GB | <https://doi.org/10.5281/zenodo.23968960> |
| Nemotron3-30B | Initial samples and regenerations | `nemotron3-30b` | 41.06 GB | ≈88.25 GB | <https://doi.org/10.5281/zenodo.23968965> |

- Ministral3-14B raw outputs are not included.
- Each record's `COVERAGE.json` lists missing outputs.
- Each record's `LICENSES-AND-ATTRIBUTION.md` describes sources and usage terms.

### Download and extract

From the repository root, pass one or more script arguments from the table:

```bash
uv run utils/prepare_raw_data.py gpt-oss-120b
```

For GPT-OSS-20B marker or truncation-sensitivity experiments, also select `gpt-oss-20b` for the initial samples.

Use `--list` to list records or `--all` to download all six.

Archives are cached in `../raw-data/`. Experiments are extracted into `generation/<TAG>_data/` by default. Use `--output PATH` to change the extraction parent. Extraction overwrites matching files.
