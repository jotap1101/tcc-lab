# AGENTS.md

System instruction and operating manual for all AI-assisted development in this repository. Follow these directives for every code generation and interaction.

## Project Overview

Research project (deep learning / computer vision) on **semantic segmentation of coffee crops** for precision agriculture. The study performs a **comparative analysis between Convolutional Neural Networks (U-Net) and Transformers (SegFormer)**.

- **Territorial focus:** Região Geográfica Imediata de Guaxupé – MG, Brazil.
- **Language:** Python (with PyTorch and Hugging Face Transformers).
- **Primary goal:** full methodological transparency and computational reproducibility through continuous versioning of the code.

## Scientific & Methodological Context

- **Data acquisition:** Google Earth Engine (GEE).
- **Spectral source:** Sentinel-2 Level-2A imagery, bands **B2, B3, B4, B8** at **10 m** spatial resolution.
- **Preprocessing:** split orbital spectral data into **512x512 px patches**.
- **Loss function:** multivariate loss combining **Dice Loss + Focal Loss + Boundary Loss**.
- **Validation:** spatial **k-fold (k=5)** with pixel-level metrics: **IoU, F1-Score, Precision, Recall**.
- **Statistical inference:** patches are not independent; report spatial-block and fold-level inference as primary and keep per-patch tests as descriptive only.
- **Explainability (XAI):**
  - U-Net (native CNN): **Grad-CAM** maps.
  - SegFormer (Transformer): **Attention Rollout** for contextual inference.

## Licensing (dual)

- **MIT** — codebase.
- **CC BY 4.0** — documentation and datasets.

## Development Structure & Writing Rules (strict)

### Code Architecture

- Development uses a **hybrid layout**: each stage is an **isolated Jupyter Notebook (`.ipynb`)** acting as an orchestration/visualization layer that imports reusable logic from the shared **`src/`** package (pure Python).
- `ruff`, `mypy` and `pytest` target **`src/`** and **`tests/`** only — never notebooks. Notebooks are not linted, typed or unit-tested directly (their structural conventions are validated in CI).
- Notebooks run in numeric order and must resolve every input path from `src/config.py` (no hardcoded paths).
- Notebooks are committed with **cleared outputs** (no saved cell outputs/figures); strip outputs before committing — CI enforces it, keeping diffs clean and free of platform-specific paths.

### Modularity

- Development is structured in **sequential, integrated stages**. Each defined sub-stage must be an **isolated Jupyter Notebook (`.ipynb`)** containing **only** the cells required to execute that specific stage.

### Single responsibility

- Each cell (markdown or code) must have **one** clear, well-defined functional responsibility.

### Markdown cells

- **Mandatory:** immediately above **every** code cell there must be a markdown cell concisely describing what the following code does.
- Language: **exclusively pt-br**.
- Tone: neutral and **impersonal** — never reference any person ("eu", "nós", "meu" are forbidden).

### Code cells

- **Identifiers (variables, functions, classes, logic): written entirely in en-US** for global standardization.
- Every code cell must include short, objective technical comments (above or to the right of each critical instruction) explaining its technical role.
- Comment language: **pt-br**, impersonal and neutral.

### Code quality & engineering principles

- Apply standard software engineering principles to **every notebook cell and to `src/`**: **DRY** — never duplicate logic; notebooks import from `src/` instead of re-typing code the package already provides; **Single Responsibility** — one concern per cell/function; **KISS** — prefer the simplest correct solution; **YAGNI** — no speculative or unused code; **Separation of Concerns** — orchestration/visualization in notebooks, reusable logic in `src/`; and **readability** — clear en-US identifiers, pt-br comments, explicit and deterministic code.
- Notebook code follows the same quality bar as `src/`: idiomatic, consistent with repo conventions, and free of dead code or duplicated blocks.

## Tech Stack & Conventions

- **Package manager:** `uv`.
- **Linting:** `ruff`.
- **Type checking:** `mypy`.
- **Tests:** `pytest`.
- Follow community and academic best practices for AI / Deep Learning / Computer Vision.

### Reproducibility

- Single source of truth for configuration: `src/config.yaml` (loaded by `config.py`).
- Fix all seeds (`python`/`numpy`/`torch`/`cuda`); commit `uv.lock`; log the full environment per run.
- **Runtime versions pinned for cross-platform consistency**: Colab and Kaggle ship different default environments, so the dependencies cell of every notebook installs the pinned versions in `requirements-runtime.txt` via `src.setup.install_runtime_requirements()`, and every run logs the full environment (versions, seeds, config hash, commit SHA — from local git or the bootstrap-written `src/.tcc_commit` — and manifest fingerprint).
- **Safe dependency installation**: each notebook's dependencies cell calls `src.setup.install_runtime_requirements()`, which installs the pins and automatically restarts the kernel when an already-imported compiled extension (e.g., `numpy`, `scipy`, `torch`) diverges from the pinned version (ABI inconsistency); the notebook is then re-executed from the first cell. Notebooks that load Transformers models also call `src.setup.remove_incompatible_torchaudio()`, which removes a `torchaudio` built for a different CUDA version (common on Kaggle) that would otherwise break the Transformers import; the project does not use audio.
- **Torch determinism enforced**: `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False` and `torch.use_deterministic_algorithms(True)` where supported; any residual nondeterminism must be documented. Os estágios `10` e `11` (SegFormer) usam `warn_only=True` porque o upsampling bilinear não tem backward determinístico no CUDA no PyTorch; seeds, cuDNN e as demais operações permanecem determinísticos, e a configuração efetiva do treino é registrada em `run.meta.json`.
- Data is registered in per-source versioned manifests (`manifest_<source>.parquet`), which record each patch's `valid_fraction`; patches below `data.min_valid_fraction` valid pixels are discarded and the remaining invalid pixels carry the ignore label `-1` (excluded from loss and metrics). Heavy artifacts live outside git, in the Drive `tcc/` root (optionally mirrored in local git-ignored `data/`, `models/`, `artifacts/`).

### Directory Structure & Artifacts

- The canonical artifact tree lives inside the Drive `tcc/` root (see "Platform Agnosticism & Storage"): `tcc/data/{raw,interim,processed,external}`, `tcc/models/`, `tcc/artifacts/`, and any deeper subfolders the pipeline needs. Notebooks create this tree on demand.
- Local `data/`, `models/` and `artifacts/` are git-ignored and, at most, mirror the Drive tree — the Drive `tcc/` root is authoritative. Exception: `data/external/` holds small immutable reference inputs (e.g., the IBGE mesh) and **is versioned** in the repo.
- **Versioned reference data**: reference inputs (e.g., `data/external/ibge/mg_rg_immediatas_2025/`) are tracked in git and delivered to the runtime alongside `src/` by the workspace bootstrap (`src/bootstrap.py`, executed in the first cell of every notebook); `data/{raw,interim,processed}` remain git-ignored mirrors of the Drive.
- **Ground truth by source**: each ground-truth source (MapBiomas, AlphaEarth, Emater, and any future source) declares its **most recent data year** (`year` in `src/config.yaml`) and is integrated in its **own dedicated code cell**, stored in its **own subfolder** under `MyDrive/tcc/data/interim/<source>/`, with its **own patch set and manifest** (`patches/<source>/`, `manifest_<source>.parquet`). Adding a source means adding a cell, never modifying another source's logic.
- **No automatic source election**: the system never picks a definitive ground-truth source. Stage `03` compares all enabled sources (areas, agreement metrics, figures) and stage `04` only records the researcher's **manual decision** (`ground_truth.chosen_source` in `src/config.yaml`), which selects which per-source patch set is used for training (`09`/`10`) — every source always has masks and patches.
- Notebook naming: `NN_verb_snake_case.ipynb` inside `notebooks/`, executed in numeric order.

### Secrets & Authentication

- Credentials (GEE OAuth token, Hugging Face token, Kaggle secrets) are read from environment variables only and are **never committed**, logged, or exposed.
- Service-account key files and other secret files (e.g., GEE `*.json` keys, `.env`) are **git-ignored** and never tracked — GEE is authenticated via OAuth with the primary account, so such keys are not required.
- **Authentication happens inside the notebooks themselves**: the code cells execute the authentication instructions with the required libraries/frameworks (e.g., GEE via OAuth with the primary account using `ee.Authenticate()`, Hugging Face `login`, Kaggle secrets), so every notebook run self-authenticates on the platform where it executes. There is no external or manual authentication step outside the notebooks.

### State of the art

- Prioritize the **official documentation** of libraries in their **latest versions**.
- Never restrict yourself to the proposed path if a superior approach exists: suggest and implement the most efficient, performant, or modern alternative for the context.

### MCP tools

Use the available MCP servers actively for repository inspection, architectural validation, and multi-step reasoning while designing the practical structure: `github`, `context7`, `gh_grep`, `sequential-thinking`, `hf-mcp-server`, `drive` (see `opencode.json`).

## Execution Environment (critical)

- Notebook and training code is **generated in this local environment**, but **executed on Google Colab or Kaggle** (Kaggle is mandatory). Notebooks must therefore be **platform-agnostic**: the same `.ipynb` runs correctly on either platform and is worked the same way (same protocol, seeds, versions and processing) — not bit-identical outputs across different hardware.
- The repository `.venv` holds the project and development dependencies and is used to **validate the CI quality gates locally** (ruff, mypy, pytest and notebook-conventions). CI (GitHub Actions) runs the same gates on push.

## Platform Agnosticism & Storage (critical)

### Platform-agnostic notebooks

- **Rule:** every notebook must run **correctly** on **Google Colab** and **Kaggle**, executing the same protocol (same code, seeds, config and processing) — results are worked identically, not required to be bit-identical across platforms. No platform-specific APIs, magic commands, hardcoded paths, or environment-dependent logic in notebooks.
- All platform detection, Drive mounting, and path resolution is centralized in `src/` (e.g., `io.py`, `config.py`) — the **only** place environment specifics live. Notebooks consume that abstraction only.
- **`src/` + reference data delivery to the runtime**: the first cell of every notebook downloads and executes `src/bootstrap.py` (stdlib-only) from the public repository (`github.com/jotap1101/tcc-lab`) — necessary because `src/` is not importable yet. The bootstrap downloads the repo tarball, extracts `src/`, `data/external/` and `requirements-runtime.txt` into the workspace, adds the workspace to `sys.path`, records the `main` commit SHA in `src/.tcc_commit` and, on Colab, seeds the `MyDrive/tcc/repo/` mirror (idempotent). `src/io.py` still exposes `sync_repo_to_workspace()`, which copies the mirror to the workspace when it already exists. No manual upload or cloning setup is required.
- **Drive on Kaggle**: Kaggle has no native Drive mount; `src/io.py` accesses Drive via the Google Drive API (OAuth token of the primary account from `GDRIVE_TOKEN`/`GDRIVE_TOKEN_FILE`) with a local cache under `/kaggle/working/drive`. Notebook code stays uniform — a single `mount_drive()` / `ensure_storage_root()` call.
- Notebooks must be deterministic and platform-consistent: same seeds, same config, same protocol on both platforms; determinism refers to the protocol, not bit-identical outputs across different hardware.

### Google Drive `tcc/` root — canonical storage

- **Rule:** the `tcc/` folder at the **root of Google Drive** (`MyDrive/tcc/`) is the single, canonical storage root for the entire project.
- Every datum, file, model, metric, figure, log, or artifact produced by the pipeline is stored **inside** `tcc/`, organized in subfolders of any required depth. Nothing is persisted outside it.
- Notebooks must **access** `tcc/` when it already exists, or **create it** (and every needed subfolder, recursively) when it does not. The notebooks themselves generate the folder structure — no pre-created layout may be assumed.
- Storage operations are **idempotent and re-runnable**: `ensure_storage_root()` succeeds whether or not `tcc/` exists. Derived artifacts (manifest, split, normalization stats, patches, weights, metrics, history, figures, XAI maps) are reused only while their input fingerprint/config hash matches; when it changes, they are regenerated in place. Historical baselines are preserved by archiving the affected folders with a `_v1` suffix (e.g., `models/unet/emater_v1`, `data/processed/archive_v1`, `artifacts/figures/archive_v1`), which the pipeline never overwrites.
- **Fingerprint-aware retraining**: per-fold metrics store `manifest_fingerprint_hash`, `split_fingerprint_hash` and `config_hash`; stages `09`/`10` retrain a fold automatically when any of them differs from the current dataset/split/config.
- Storage paths are resolved from `src/config.yaml` / `config.py`; notebooks never hardcode Drive paths.

## Repository Structure

- **`tcc-docs/`** is a **git submodule** (`tcc-docs`) containing only theoretical material: images, literature-review articles, defense slides, the research project, etc. Treat it as **read-only** — never modify it.
- **`PLAN.md`** is the authoritative roadmap: it defines phase ordering and each notebook's inputs/outputs. Notebooks are executed following it.
- **`src/`** is the shared package (config, io/bootstrap/setup, data/*, losses, metrics, evaluation, comparative, trainer, models, xai) — the only target of `ruff`/`mypy`/`pytest`. `src/setup.py` exposes the standard runtime prologue (`RuntimeContext.initialize()`: platform detection, canonical storage resolution, config load) shared by the notebooks.
- **`scripts/`** holds one-off local utilities that generate OAuth tokens (Drive, GEE) for Kaggle (`generate_drive_token.py`, `generate_gee_credentials.py`) — never executed by the notebooks.
- **`secrets/`** is versioned as **templates only**: `README.md` and `.env.example`. Real tokens (git-ignored `drive_token.json`, `earthengine_credentials.json`) are never tracked.
- **`requirements-runtime.txt`** pins the exact runtime library versions that the dependencies cell of every notebook installs on every platform.
- **`data/external/`** holds small immutable reference inputs (e.g., the IBGE mesh) and **is versioned** in the repo, delivered to the runtime alongside `src/` by the workspace bootstrap; `data/{raw,interim,processed}` remain git-ignored mirrors of the Drive.
- **`opencode.json`** is local-only AI-assistant configuration (it holds the Drive MCP OAuth `clientSecret`) — git-ignored and never versioned; treat it as machine-local state.

## Status

All planned stages `00`–`17` are implemented and versioned. Stage-by-stage details live in `PLAN.md`; reproduction steps in `docs/REPRODUCIBILITY.md`; methodological decisions and known limitations in `docs/DECISIONS.md`.

### Data pipeline

- **Acquisition (`01`) and reference masks (`02`):** Sentinel-2 mosaics via GEE per source year; per-source masks for MapBiomas 2025, AlphaEarth 2024 and Emater 2018.
- **Source comparison and decision (`03`–`04`):** multi-source diagnostic plus the manual decision record (`ground_truth.chosen_source`, currently `emater`).
- **Preprocessing and dataset (`05`–`08`):** composite per year, per-source 512×512 patches with manifest (patches below `data.min_valid_fraction` valid pixels are discarded), spatial k-fold split (k=5) and EDA. Pixels outside the AOI carry `-1` and are excluded from loss and metrics.

### Training, evaluation and statistics

- **Training (`09`–`10`):** single protocol from `src/trainer.py` (same loss, Adam + cosine schedule, seeds, folds, metrics). U-Net is trained from scratch; SegFormer (`nvidia/mit-b1`) uses a pretrained encoder with the first projection adapted from 3 to 4 bands and a head initialized from scratch. This asymmetry is a documented limitation (`docs/DECISIONS.md`, D5).
- **Evaluation (`11`):** pixel-level metrics per patch/fold/aggregate, binary predictions and per-patch probability histograms (`EVALUATION_SCHEMA_VERSION = 2`).
- **Comparison (`12`):** per-patch tests are **descriptive** (patches are spatially dependent); the primary inference uses spatial blocks and folds (`src/spatial_inference.py`), plus threshold sensitivity (`src/thresholds.py`: average precision and leave-one-fold-out calibrated threshold). `COMPARATIVE_SCHEMA_VERSION = 2`.

### Explainability

- **Grad-CAM (`13`):** deepest encoder (`encoders[-1]`), score over the reference coffee region, min-max normalization restricted to valid pixels; explains the same patches as Attention Rollout (`select_shared_patches`).
- **Attention Rollout (`14`):** last hierarchical stage (square attention), mean heads, residual connections, row normalization, layer composition; query tokens weighted by the predicted coffee probability (valid pixels only) to avoid attention-sink accumulation; map saturated at the 95th percentile of valid pixels (`percentile_95`) because the corner sink still dominated the min-max scale. Attention is extracted with `output_attentions=True` in `eager` mode.
- Known limits: few explained patches, gradient- and attention-based maps are not directly comparable, no fidelity evaluation.

### Synthesis, dissemination and communication

- **Synthesis (`15`):** CSV/LaTeX tables (including spatial inference, threshold sensitivity and epoch-selection optimism) and summary figures, with an input fingerprint (no retraining or re-evaluation).
- **Dissemination (`16`):** chosen-source dataset (CC BY 4.0) and per-fold U-Net/SegFormer weights (MIT) published to the Hugging Face Hub with cards, audit metadata and idempotent uploads.
- **Monograph visuals (`17`):** 18 figures and up to 8 tables with captions (`captions.tex`/`captions.md`) for the monograph, paper and slides, reading stage 03–15 artifacts only.

### Figures

- Every figure uses `src/figstyle.py`: final print size (16 cm width, 8–10 pt fonts), colorblind-safe palette, **PNG at 300 dpi and vector PDF** side by side. Renderers return `dict[str, bytes]`; `figstyle.persist_figure` writes all formats next to the canonical PNG.
- Presentation parameters live in `src/figstyle.py`, never in `config.yaml` (the config hash is the training/evaluation fingerprint).
- Figures are derived artifacts: save functions regenerate them on every run.

### Package, quality and baselines

- The shared package covers config, io/bootstrap/setup, data/*, losses, metrics, evaluation, thresholds, spatial_inference, comparative, trainer, models/{unet,segformer}, xai/{common,gradcam,attention_rollout}, synthesis, monograph, release and figstyle.
- `tests/` and CI (ruff, mypy, pytest, notebook conventions) back the package.
- The first U-Net run (pre-filter dataset and pre-fix bbox/spatial split) is preserved as `emater_v1`, with dataset metadata in `data/processed/archive_v1` and figures in `artifacts/figures/archive_v1`; its `BASELINE.json` records the known bbox/split issue.
- Bumping a stage's schema version (`EVALUATION_`, `COMPARATIVE_`, `GRADCAM_`, `ATTENTION_ROLLOUT_`, `SYNTHESIS_`, `MONOGRAPH_SCHEMA_VERSION`) invalidates its artifacts and those downstream; stages must then be rerun in order (see `docs/REPRODUCIBILITY.md`, section 7).
