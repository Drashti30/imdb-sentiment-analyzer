---
title: IMDb Movie Review Sentiment Analyzer
emoji: 🎬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
python_version: '3.12'
pinned: false
---

# IMDb Movie Review Sentiment Analyzer

By Drashti Miteshkumar Mehta. Version 3.0.0.

## Setup

Keep the existing Space name and place its original `IMDB Dataset.csv` in the project root (columns `review`, `sentiment`; positive/negative labels). The dataset is not bundled. Replace the previous application files as a coordinated set; internal APIs differ from earlier code snippets.

Local: `uv sync --extra dev` then `uv run python app.py`. Tests: `uv run pytest`. For Hugging Face Spaces upload the root files and existing CSV. The application trains lazily on first request. Cold-start training and memory use depend on hardware.

Optional transformer: `uv sync --extra transformer` locally; on Spaces replace requirements.txt with the combined dependency contents of requirements.txt and the transformer dependency lines in requirements-transformer.txt (omit its `-r requirements.txt` line). Set `ENABLE_TRANSFORMERS=true`. Pin `MODEL_REVISION` to a verified checkpoint commit for reproducibility. The pretrained SST-2 checkpoint is not locally fine-tuned or calibrated. Inputs above 512 tokens are truncated. CPU inference can be slow.

Optional metadata: verify source access and data-use permissions, then set `ENABLE_METADATA=true`. Fetches the supplied Quantavil gzip URL on demand, with a seven-day cache and stale fallback. No weekly scheduler runs inside this app; the upstream refresh is independent. No dataset or posters redistributed in this archive.

## Evaluation

Exact normalized duplicate and conflicting-label removal precedes a stratified 70/15/15 split. Models are fit on training, calibrated on calibration, evaluated on test. Near-duplicate leakage is not ruled out. Benchmark comparisons share a sample within each run. Test metrics should not guide model selection; use additional validation data for tuning. Bootstrap accuracy intervals are conditional on the fitted model. Feature attribution explains the raw logistic logit. Metadata analytics are separate from review sentiment; they are not joined without a valid title identifier.

## Limitations

No application code, tests, training, dependency installation, downloads or deployment were executed during archive preparation, at the author's request. Dependencies are proposed compatible ranges, not a verified lockfile. No measured accuracy, latency or production readiness is claimed. Validate before publishing. The existing public Space can expose source files. Application telemetry is process-local and does not retain review text; platform logs and upload storage are separate concerns.
