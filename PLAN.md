# PLAN.md — Roteiro de Implementação

Roteiro definitivo de execução para o estudo comparativo **U-Net (CNN) vs SegFormer (Transformer)** em **segmentação semântica de lavouras cafeeiras** (Guaxupé – MG, Brasil) usando imagens Sentinel-2 Nível-2A.

> `AGENTS.md` é a fonte única de verdade para regras de codificação, formatação, idioma e infraestrutura. Todo artefato descrito aqui deve estar em conformidade com ele.

## 1. Propósito

Guiar a implementação sequencial e modular de todo o pipeline — da aquisição no Google Earth Engine à análise de explicabilidade — preservando transparência metodológica e reprodutibilidade computacional.

## 2. Decisões de arquitetura (MLOps)

### Arquitetura e configuração

- **Layout híbrido**: notebooks Jupyter enxutos (`.ipynb`) atuam como camada de orquestração/visualização; toda lógica reutilizável vive no pacote compartilhado **`src/`** (Python puro), único alvo de `ruff`, `mypy` e `pytest`.
- **Fonte única de verdade**: `src/config.yaml` (carregado por `config.py`) centraliza caminhos, bandas, tamanho de patch, hiperparâmetros e sementes. Nenhum caminho hardcoded nos notebooks.
- **Dados orientados por manifesto**: cada fonte de ground truth tem um manifesto próprio `manifest_<fonte>.parquet` que registra cada patch (`patch_id`, `tile_id`, `fold`, bbox, `coffee_ratio`, `mask_source`, caminhos). É a espinha dorsal da reprodutibilidade.
- **Protocolo de treinamento idêntico** entre modelos: mesmo split, perda, otimizador, scheduler, métricas e semente — apenas a arquitetura difere. Isso garante uma comparação cientificamente justa.

### Execução e plataformas

- **Notebooks agnósticos de plataforma**: todo notebook executa **corretamente** no **Google Colab e no Kaggle**, com o mesmo protocolo (mesmo código, sementes, config e processamento). Toda detecção de ambiente, montagem do Drive e resolução de caminhos é abstraída em `src/` — notebooks nunca usam caminhos ou APIs específicos de plataforma.
- **Abstração de armazenamento (`src/io.py`)**: contrato único para detecção de plataforma, montagem do Drive e resolução de caminhos. Expõe no mínimo:
  - `detect_platform()`;
  - `mount_drive()` — Colab nativo; Kaggle via Drive API com cache local;
  - `ensure_storage_root()` — idempotente, cria `MyDrive/tcc/` e subpastas quando ausentes;
  - `resolve_storage_paths()` — construído a partir do `config.yaml`;
  - `sync_repo_to_workspace()` — copia o espelho `MyDrive/tcc/repo/` quando ele existe.

  Notebooks consomem apenas este módulo.
- **Entrega do `src/` ao runtime**: a primeira célula de todo notebook baixa e executa `src/bootstrap.py` (somente stdlib) do repositório público. O bootstrap:
  - extrai `src/`, `data/external/` e `requirements-runtime.txt` para o workspace;
  - adiciona o workspace ao `sys.path`;
  - grava o SHA do commit de `main` em `src/.tcc_commit` (API do GitHub, com fallback Atom);
  - no Colab, cria o espelho `MyDrive/tcc/repo/` (idempotente).

  O `sync_repo_to_workspace()` copia do espelho quando ele já existe — não há upload manual nem configuração de clonagem.
- **Dependências específicas de plataforma**: bibliotecas atreladas a um host (ex.: `google.colab`, secrets do Kaggle) são fornecidas pela plataforma e usadas apenas dentro de `src/`. Elas **não** entram em `pyproject.toml`/`uv.lock`, mantendo o repositório agnóstico de ambiente.
- **CI (GitHub Actions)**: executa `ruff` + `mypy` + `pytest` no push; treinos pesados de GPU rodam no Colab/Kaggle com artefatos persistidos na raiz `tcc/` do Drive.

### Armazenamento e dados

- **Armazenamento canônico no Google Drive**: a pasta `tcc/` na **raiz do Google Drive** (`MyDrive/tcc/`) é a raiz única de armazenamento para todo dado, modelo, métrica, figura e log. Notebooks a acessam se já existir, ou a criam (e qualquer subpasta necessária) caso contrário.
- **Pipeline idempotente e re-executável**: reexecutar um notebook é seguro — ele abre/cria a árvore `tcc/`. Artefatos derivados (manifesto, split, estatísticas de normalização, patches, pesos, métricas, histórico e figuras) são reutilizados apenas enquanto o fingerprint das entradas e o hash da configuração coincidem. Quando mudam, são regenerados no lugar. Baselines históricos são arquivados com sufixo `_v1` (ex.: `models/unet/emater_v1`, `data/processed/archive_v1`, `artifacts/figures/archive_v1`), que o pipeline nunca sobrescreve.
- **Filtro de validação do dataset**: patches com fração de pixels válidos abaixo de `data.min_valid_fraction` são descartados (área fora do AOI). Pixels inválidos remanescentes recebem o rótulo de ignorado `-1` e são excluídos da perda e das métricas. O manifesto registra `valid_fraction` por patch e tem schema versionado; o metadata registra `bbox_schema_version` para invalidar manifestos gerados com cálculo de `bbox` antigo sem reenviar os patches.
- **Ground truth por fonte**: cada fonte (MapBiomas, AlphaEarth, Emater e futuras) declara o seu **ano mais recente** (`year` em `src/config.yaml`). Cada uma é integrada em **célula de notebook dedicada** e armazenada em **subpasta própria** sob `MyDrive/tcc/data/interim/<fonte>/`, com **conjunto próprio de patches e manifesto** (`patches/<fonte>/`, `manifest_<fonte>.parquet`). Adicionar uma fonte significa adicionar uma célula — nunca modificar a lógica de outra fonte.
- **Sem eleição automática**: o estágio 03 compara todas as fontes e o estágio 04 registra a decisão **manual** do pesquisador (`ground_truth.chosen_source`), que apenas seleciona o conjunto de patches do treino (09/10).

### Autenticação, qualidade e publicação

- **Autenticação dentro dos notebooks**: toda etapa de autenticação (GEE, Hugging Face, Kaggle) é executada nas próprias células com as bibliotecas necessárias — ex.: GEE via OAuth com a conta principal (`ee.Authenticate()`, token persistido na raiz `tcc/` do Drive). Credenciais nunca são commitadas; não há etapa externa/manual de autenticação.
- **Princípios de qualidade de código**: DRY, Responsabilidade Única, KISS, YAGNI e Separação de Conceitos se aplicam em todo o projeto. Notebooks orquestram/visualizam e nunca reimplementam ou duplicam lógica que vive em `src/`; o código de notebook atende ao mesmo padrão de qualidade do pacote compartilhado.
- **Publicação**: dataset (CC BY 4.0) e pesos de modelo publicados no Hugging Face Hub.

## 3. Layout de diretórios

```bash
tcc/
├── AGENTS.md                      # fonte de verdade (regras)
├── PLAN.md                        # este roteiro
├── pyproject.toml / uv.lock       # uv + ruff + mypy + pytest
├── src/                           # pacote compartilhado (lógica reutilizável)
│   ├── config.py + config.yaml
│   ├── bootstrap.py  setup.py  io.py  utils.py
│   ├── data/{augmentations,dataset,eda,gee_client,mask_comparison,mask_utils,patch_generation,preprocessing,raster_utils,source_decision,spatial_split}.py
│   ├── losses.py
│   ├── metrics.py
│   ├── figstyle.py               # estilo e saída das figuras (16 cm, PNG 300 dpi + PDF)
│   ├── evaluation.py
│   ├── thresholds.py             # AP, limiar calibrado (histogramas de probabilidade)
│   ├── spatial_inference.py      # inferência por blocos espaciais e por dobras
│   ├── comparative.py
│   ├── synthesis.py
│   ├── monograph.py
│   ├── trainer.py
│   ├── models/{unet,segformer}.py
│   └── xai/{common,gradcam,attention_rollout}.py
├── docs/                          # REPRODUCIBILITY.md (passo a passo) e DECISIONS.md (decisões e limitações)
├── tests/                         # pytest somente sobre src/
├── notebooks/                     # 18 arquivos .ipynb sequenciais
├── scripts/                       # geradores de tokens OAuth (Drive, GEE) — uso local
├── secrets/                       # apenas templates versionados (README.md, .env.example)
├── data/{raw,interim,processed}/            # espelho git-ignored de MyDrive/tcc/data
│   └── external/                            # dados de referência VERSIONADOS (ex.: malha IBGE)
├── models/                        # espelho git-ignored de MyDrive/tcc/models
├── artifacts/                     # espelho git-ignored de MyDrive/tcc/artifacts
└── .github/workflows/ci.yml       # ruff + mypy + pytest
```

**Layout de armazenamento (canônico — raiz `tcc/` do Google Drive).** Os notebooks criam/acessam esta árvore sob demanda; nenhuma pasta pré-criada pode ser assumida:

```bash
MyDrive/tcc/                       # raiz canônica de todo o armazenamento do projeto (criada/acessada pelos notebooks)
├── data/{raw,interim,processed,external}/   # dados espectrais, máscaras, patches
│   └── interim/{mapbiomas,alphaearth,emater,...}/   # ground truth por fonte (ano próprio)
├── models/{unet,segformer}/       # pesos (espelhados localmente, git-ignored; baselines: *_v1/)
├── artifacts/{metrics,figures,runs,xai}/   # métricas, figuras, logs e mapas de XAI (baselines: *_v1/ e archive_v1/)
├── repo/src/                      # espelho do código-fonte (entrega do src/ ao runtime)
├── secrets/                       # tokens OAuth persistidos (GEE, Drive) — nunca versionar
└── ...                            # qualquer subpasta mais profunda exigida pelo pipeline
```

## 4. Fluxo de dados

```bash
Malha vetorial IBGE (Região Geográfica Imediata 310044) → polígono AOI
GEE Sentinel-2 L2A (B2/B3/B4/B8) filtrado pelo AOI
  → mosaicos sem nuvens por ano (QA60)                  [01]
  → máscaras de referência por fonte (ano próprio)      [02]
  → comparação de máscaras por fonte + decisão manual   [03, 04]
  → composites alinhados e normalizados por ano         [05]
  → patches 512x512 filtrados por pixels válidos + manifesto por fonte  [06]
  → atribuição espacial k-fold por fonte                [07]
  → EDA / estatísticas de normalização por fonte        [08]
  → treino U-Net / SegFormer (k=5, fonte escolhida)     [09, 10]
  → predições + métricas por pixel (IoU/F1/P/R)        [11]
  → comparação estatística                         [12]
  → Grad-CAM + Attention Rollout                   [13, 14]
  → figuras para a monografia                         [15]
  → empacotamento + publicação                        [16]
  → elementos visuais didáticos (metodologia/resultados) [17]
```

## 5. Fases e notebooks

Cada notebook é um estágio isolado com uma única responsabilidade e entradas/saídas declaradas. A ordem de execução é numérica.

| Notebook                                   | Fase                 | Entrada → Saída                                                                                         |
| ------------------------------------------ | -------------------- | ------------------------------------------------------------------------------------------------------- |
| `00_setup_environment.ipynb`               | 0. Setup             | — → ambiente pronto, `src/` entregue, raiz `tcc/` do Drive resolvida, config carregada, GEE autenticado |
| `01_gee_sentinel2_acquisition.ipynb`       | 1. Aquisição         | malha IBGE (310044) → polígono AOI → mosaicos GeoTIFF Sentinel-2 L2A por ano das fontes |
| `02_gee_reference_masks.ipynb`             | 1. Aquisição         | cada fonte (MapBiomas 2025/AlphaEarth 2024/Emater 2018) → máscaras binárias de 10 m por fonte |
| `03_mask_sources_comparison.ipynb`         | 2. Ground Truth      | máscaras por fonte → diagnóstico comparativo (todas as fontes e pares) |
| `04_source_decision.ipynb`                 | 2. Ground Truth      | relatório comparativo → registro da decisão manual da fonte de treino |
| `05_preprocessing.ipynb`                   | 3. Pré-processamento | mosaicos por ano → composites sem nuvens normalizados (alinhados à máscara de referência do ano) |
| `06_patch_generation.ipynb`                | 3. Dataset           | composites+máscaras por fonte → patches 512x512 filtrados por pixels válidos + manifesto por fonte |
| `07_spatial_kfold_split.ipynb`             | 3. Dataset           | manifesto por fonte → manifesto com `fold` por fonte |
| `08_dataset_eda.ipynb`                     | 3. Dataset           | manifesto por fonte → estatísticas de normalização + verificações de sanidade por fonte |
| `09_train_unet.ipynb`                      | 4. Treinamento       | dataset filtrado da fonte escolhida → pesos do U-Net + métricas/histórico por dobra (retreino por fingerprint) |
| `10_train_segformer.ipynb`                 | 4. Treinamento       | dataset filtrado da fonte escolhida → pesos do SegFormer + métricas/histórico por dobra (protocolo único, retreino por fingerprint) |
| `11_evaluation.ipynb`                      | 5. Avaliação         | pesos por dobra → predições e histogramas de probabilidade persistidos + IoU/F1/P/R em nível de pixel (por patch, por dobra e agregado) |
| `12_comparative_analysis.ipynb`            | 5. Avaliação         | métricas e histogramas → comparação (patches, blocos espaciais, dobras), sensibilidade ao limiar + mapas de erro |
| `13_xai_gradcam_unet.ipynb`                | 6. XAI               | U-Net → mapas de calor Grad-CAM                                                                         |
| `14_xai_attention_rollout_segformer.ipynb` | 6. XAI               | SegFormer → mapas Attention Rollout                                                                     |
| `15_results_synthesis.ipynb`               | 7. Síntese           | tudo → figuras/tabelas para a monografia                                                                |
| `16_export_release.ipynb`                  | 7. Disseminação      | patches+pesos → dataset + modelos no HF Hub                                                             |
| `17_monograph_figures.ipynb`               | 8. Comunicação       | artefatos 03–15 → figuras e tabelas didáticas + legendas em `artifacts/monograph/<fonte>/`              |

## 6. Esquema de config e artefatos

### `config.yaml`

- **`aoi`** — código da região `310044`, `vector_source` `ibge_mesh` e `mesh_path` apontando para `data/external/ibge/mg_rg_immediatas_2025/`.
- **`data`** — `collection`, `dates` (fallback para fontes sem `year`), `bands`, `patch_size`, `coffee_min_ratio`, `min_valid_fraction` (fração mínima de pixels válidos por patch), `cloud_threshold`, `crs` e `export`.
- **`gee`** — `project`, ID do projeto Cloud para `ee.Initialize`.
- **`ground_truth`** — `chosen_source` (decisão manual) e bloco `sources` com `year` próprio por fonte, `collection_id`/`collection_filter`, classe/limiar e `enabled`.
- **`splits.fold_count`** e **`reproducibility.seed`**.
- **`model`** — `unet_channels` e `segformer_variant`.
- **`loss`** — pesos de cada termo (Dice, Focal e Boundary).
- **`augmentation`** — aumentações geométricas determinísticas reseedadas por época: `hflip_prob`, `vflip_prob` e `rot90_prob`.
- **`training`** — `lr`, `epochs`, `batch_size`, `weight_decay` e `num_workers`.
- **`storage`** — raiz `tcc/` do Drive e todas as subpastas (`data`, `models`, `artifacts`, `repo`, `secrets`, ...). Todos os caminhos são resolvidos daqui, nunca hardcoded; o diretório `artifacts/monograph/` é derivado de `artifacts/` quando não declarado.

### Manifesto

Colunas de `manifest_<fonte>.parquet`:

- `patch_id`, `tile_id`, `fold`, `row`, `col`, `bbox`;
- `coffee_ratio`, `valid_fraction`;
- `mask_source`, `image_path`, `mask_path`.

`coffee_ratio` é medido apenas sobre os pixels válidos do patch; `valid_fraction` registra a fração dentro do AOI.

### Artefatos por estágio

Todos ficam sob a raiz `tcc/` do Drive, com caminhos resolvidos de `config.yaml`.

| Estágio | Artefato | Caminho |
| --- | --- | --- |
| 06/07 | manifesto com `fold` por fonte | `data/processed/manifest_<fonte>.parquet` |
| 08 | estatísticas de normalização por banda | `data/processed/normalization_stats_<fonte>.json` |
| 09/10 | pesos por dobra | `models/{model}/{fonte}/fold_{i}.pt` |
| 09/10 | métricas por dobra | `artifacts/metrics/{model}/{fonte}/fold_{i}.json` |
| 09/10 | histórico e metadata de execução | `artifacts/runs/{model}/{fonte}/fold_{i}.json` + `run.meta.json` |
| 11 | avaliação por dobra e resumo | `artifacts/metrics/{model}/{fonte}/evaluation/{fold_{i}.json,summary.json}` |
| 11 | métricas por patch e predições binárias | `artifacts/metrics/{model}/{fonte}/evaluation/patch_metrics_fold_{i}.parquet` e `predictions_fold_{i}.npz` |
| 11 | histogramas de probabilidade por patch (café/não-café, 256 bins) | `artifacts/metrics/{model}/{fonte}/evaluation/probability_histograms_fold_{i}.npz` |
| 12 | comparação estatística: testes por patch (descritivos), inferência por blocos espaciais e dobras, sensibilidade ao limiar (AP, limiar calibrado leave-one-fold-out) | `artifacts/metrics/comparative/<fonte>/comparison.json` |
| 13 | mapas e metadata Grad-CAM | `artifacts/xai/gradcam/unet/<fonte>/{gradcam_maps.npz,gradcam_metadata.json}` |
| 14 | mapas e metadata Attention Rollout | `artifacts/xai/attention_rollout/segformer/<fonte>/{attention_rollout_maps.npz,attention_rollout_metadata.json}` |
| 15 | tabelas (inclui `inference_spatial` e `threshold_sensitivity`) e resumo da síntese | `artifacts/synthesis/<fonte>/{tables/*.csv,tables/*.tex,summary.json,synthesis_metadata.json}` |
| 16 | auditoria da publicação | `artifacts/release/<fonte>/release.json` |
| 17 | figuras, tabelas, legendas e inventário | `artifacts/monograph/<fonte>/{figures/*.{pdf,png},tables/*.{csv,tex},captions.{tex,md},inventory.json}` |

As métricas de treino guardam `manifest_fingerprint_hash`, `split_fingerprint_hash` e `config_hash`.

### Figuras

Figuras ficam em `artifacts/figures/`:

- `comparison_`, `error_maps_`, `inference_` e `threshold_` `<região>_<ano>_<fonte>.png` — estágio 12;
- todas as figuras são geradas no tamanho final de impressão (16 cm de largura, `src/figstyle.py`) em PNG a 300 dpi e PDF vetorial lado a lado;
- `gradcam_unet_<região>_<ano>_<fonte>.png` — estágio 13;
- `attention_rollout_segformer_<região>_<ano>_<fonte>.png` — estágio 14;
- `synthesis_{training_curves,evaluation_overview,xai_relevance}_<região>_<ano>_<fonte>.png` — estágio 15;
- `evaluation_<região>_<ano>_<fonte>_<modelo>.png` — estágio 11; `split_kfold_*`, `eda_*` e `mask_sources_comparison_*` — estágios 07, 08 e 03;
- cada figura tem também o `.pdf` vetorial com o mesmo nome;
- `artifacts/monograph/<fonte>/figures/*.{pdf,png}` e `tables/*.{csv,tex}` — estágio 17 (PDF vetorial e PNG de 300 dpi, mais `captions.tex`/`captions.md` e `inventory.json`).

### Baselines históricos

Baselines ficam em `models/{model}/{fonte}_v1/`, `artifacts/metrics|runs/{model}/{fonte}_v1/`, `data/processed/archive_v1/` e `artifacts/figures/archive_v1/`.

## 7. Rastreador de progresso

### Fase 0 — Setup

- [x] `00_setup_environment.ipynb` — preparação do ambiente:
  - detecção de plataforma, montagem do Drive e resolução da raiz `tcc/`;
  - entrega do `src/` — a primeira célula baixa e executa `src/bootstrap.py`, que extrai `src/`, `data/external/` e `requirements-runtime.txt`, adiciona o workspace ao `sys.path`, grava `src/.tcc_commit` e cria o espelho `MyDrive/tcc/repo/` no Colab;
  - instalação de dependências (`requirements-runtime.txt`);
  - autenticação do GEE e aplicação das sementes + flags determinísticas;
  - carregamento da config e auto-verificação do ambiente.
- [x] `src/io.py` — detecção de plataforma, montagem do Drive, garantia/resolução da raiz `tcc/` e entrega do `src/`, com testes unitários.
- [x] `pyproject.toml` (uv, ruff, mypy, pytest).
- [x] `requirements-runtime.txt` — versões pinadas instaladas pela célula de dependências de cada notebook via `src.setup.install_runtime_requirements()`, com reinício automático do kernel quando uma extensão compilada já carregada diverge.
- [x] `uv.lock` (gerado via `uv lock`).
- [x] `.github/workflows/ci.yml` (ruff + mypy + pytest + validação de notebooks).

### Fase 1 — Aquisição

- [x] `01_gee_sentinel2_acquisition.ipynb` — importação da malha IBGE (polígono AOI) + aquisição Sentinel-2.
- [x] `02_gee_reference_masks.ipynb` — máscaras de referência por fonte.

### Fase 2 — Ground Truth

- [x] `03_mask_sources_comparison.ipynb` — comparação de todas as fontes (áreas, concordância entre todos os pares, figura multi-painel).
- [x] `04_source_decision.ipynb` — registro da decisão manual da fonte de treino (sem eleição automática).

### Fase 3 — Pré-processamento e Dataset

- [x] `05_preprocessing.ipynb` — composites alinhados e normalizados por ano.
- [x] `06_patch_generation.ipynb` — patches 512x512 por fonte + manifesto `manifest_<fonte>.parquet`:
  - descarta patches abaixo de `data.min_valid_fraction` de pixels válidos;
  - registra `valid_fraction`;
  - versiona o cálculo de `bbox` (`bbox_schema_version`).
- [x] `07_spatial_kfold_split.ipynb` — divisão espacial k-fold por fonte:
  - k-means determinístico em numpy puro sobre centroides das bboxes corrigidas;
  - `fold` gravado no manifesto e `split_<fonte>.meta.json` para idempotência;
  - recalculada quando mudam o fingerprint do manifesto, o schema do split ou o schema de `bbox`.
- [x] `08_dataset_eda.ipynb` — estatísticas de normalização por banda (média, desvio, fração de NaN):
  - persistidas em `normalization_stats_<fonte>.json` com fingerprint;
  - verificações de sanidade e figura de resumo por fonte, regenerada a cada execução.

### Fase 4 — Treinamento

- [x] `09_train_unet.ipynb` — treino do U-Net na fonte escolhida com o protocolo único (`src/trainer.train_fold`):
  - perda multivariada, Adam + cosine annealing e dobras 0..4;
  - pesos em `models/unet/<fonte>/fold_i.pt`;
  - métricas, histórico e metadata de execução por dobra;
  - métricas guardam `manifest_fingerprint_hash`/`config_hash`, e dobras desatualizadas são retreinadas automaticamente;
  - o primeiro treino (dataset sem filtro) está preservado em `emater_v1`/`archive_v1`.
- [x] `10_train_segformer.ipynb` — treino do SegFormer (`model.segformer_variant`, padrão `nvidia/mit-b1`) com o mesmo `src/trainer.train_fold` do estágio 09:
  - mesmas dobras, perda, otimizador, scheduler, sementes e métricas;
  - primeira projeção adaptada de 3 para 4 bandas (pesos RGB preservados; quarto canal = média dos três);
  - cabeça de segmentação inicializada do zero (checkpoint de backbone ImageNet);
  - logits de 1/4 de resolução reamostrados bilinearmente para a entrada;
  - pesos em `models/segformer/<fonte>/fold_i.pt`; métricas/histórico e `run.meta.json` sob `artifacts/{metrics,runs}/segformer/<fonte>/`.

### Fase 5 — Avaliação

- [x] `11_evaluation.ipynb` — inferência dos pesos por dobra (estágios 09/10) sobre a validação espacial:
  - IoU/F1/Precisão/Revocação em nível de pixel (por patch, por dobra e agregado micro), ignorando `-1`;
  - persiste `evaluation/{fold_{i}.json,summary.json,patch_metrics_fold_{i}.parquet,predictions_fold_{i}.npz,probability_histograms_fold_{i}.npz}` por modelo/fonte e figura de resumo (PNG + PDF);
  - os histogramas de probabilidade (256 bins, por patch, café e não-café) permitem a análise de limiar do estágio 12 sem nova inferência;
  - `EVALUATION_SCHEMA_VERSION = 2`; reutiliza artefatos apenas quando manifesto, split, config, hash dos pesos e esquema coincidem.
- [x] `12_comparative_analysis.ipynb` — comparação estatística entre U-Net e SegFormer:
  - diferença SegFormer − U-Net; por patch (IC bootstrap, t pareado, Wilcoxon com Holm, d_z de Cohen, delta de Cliff), **descritivo** porque os patches não são independentes;
  - inferência principal por blocos espaciais (3×3 patches; bootstrap de blocos e inversão de sinais, com Holm) e por dobras (IC t, n = 5), em `src/spatial_inference.py`;
  - sensibilidade ao limiar (`src/thresholds.py`): precisão média (AP) e limiar calibrado leave-one-fold-out por modelo;
  - resultado em `artifacts/metrics/comparative/<fonte>/comparison.json` (`COMPARATIVE_SCHEMA_VERSION = 2`);
  - figuras comparativa, de inferência (floresta de ICs), de limiar e mapas de erro (TP/FP/FN/ignorado), em PNG + PDF;
  - reutiliza a análise apenas quando os fingerprints e os pesos do estágio 11 coincidem.

### Fase 6 — XAI

- [x] `13_xai_gradcam_unet.ipynb` — Grad-CAM da U-Net na fonte escolhida:
  - pesos da dobra de cada patch (estágio 09) e resumo vigente do estágio 11;
  - camada-alvo no codificador mais profundo (`encoders[-1]`);
  - pontuação pela soma dos logits da classe café na região de referência do patch;
  - mapa reamostrado bilinearmente; normalização min-max **apenas sobre pixels válidos**, com zero fora do AOI (`GRADCAM_SCHEMA_VERSION = 2`);
  - patches representativos escolhidos deterministicamente (maior/menor IoU, maior proporção de café e IoU mediano);
  - mapas e metadata em `artifacts/xai/gradcam/unet/<fonte>/` e figura (PNG + PDF) em `artifacts/figures/`;
  - reutiliza apenas quando resumo do estágio 11, pesos das dobras e configuração coincidem.
- [x] `14_xai_attention_rollout_segformer.ipynb` — Attention Rollout do SegFormer na fonte escolhida:
  - pesos da dobra de cada patch (estágio 10) e resumo vigente do estágio 11;
  - rollout na última etapa do codificador hierárquico (atenção quadrada, redução espacial 1:1);
  - média das cabeças, conexões residuais (`+ I`), normalização das linhas e composição das camadas;
  - sem token CLS, a relevância é a média das linhas **ponderada pela probabilidade predita de café** (restrita aos pixels válidos), o que evita o acúmulo em *attention sinks* (`ATTENTION_ROLLOUT_SCHEMA_VERSION = 2`);
  - normalização apenas sobre pixels válidos, saturada no percentil 95 (`percentile_95`) para que um token-sumidouro de canto não domine a escala; mesmos patches do estágio 13 (`select_shared_patches`: IoU médio dos dois modelos, ≥ 5% de café);
  - mapa persistido em `artifacts/xai/attention_rollout/segformer/<fonte>/` e figura (PNG + PDF);
  - atenção extraída em modo `eager`, apenas forward (GPU quando disponível, CPU como fallback);
  - reutiliza apenas quando resumo do estágio 11, pesos das dobras e configuração coincidem.

### Fase 7 — Síntese e Disseminação

- [x] `15_results_synthesis.ipynb` — síntese dos resultados da fonte escolhida a partir dos artefatos dos estágios 06–14:
  - tabelas CSV e LaTeX para dataset por fonte, treinamento por modelo/dobra (com o IoU da época final e o viés de seleção de época), avaliação por dobra e agregada, comparação emparelhada, inferência espacial, sensibilidade ao limiar e relevância de XAI dentro/fora da referência de café;
  - figuras de curvas de treino, visão geral da avaliação/comparação e relevância quantitativa do Grad-CAM e do Attention Rollout;
  - persistência em `artifacts/synthesis/<fonte>/` (tabelas e resumo) e `artifacts/figures/` (figuras), com fingerprint das entradas;
  - não retreina nem reavalia.
- [x] `16_export_release.ipynb` — publicação da fonte escolhida no Hugging Face Hub:
  - dataset (patches, máscaras, manifesto com caminhos relativos e estatísticas de normalização; CC BY 4.0);
  - pesos por dobra da U-Net e do SegFormer (MIT), com model cards e `model_config.json` (arquitetura, métricas, hiperparâmetros e fingerprints);
  - autenticação com `HF_TOKEN` dentro do notebook e criação dos repositórios (públicos ou privados);
  - publicação idempotente (fingerprint de dataset/pesos/configuração e verificação dos arquivos remotos);
  - auditoria em `artifacts/release/<fonte>/release.json`.

### Fase 8 — Comunicação

- [x] `17_monograph_figures.ipynb` — elementos visuais didáticos para os capítulos de metodologia e resultados:
  - 18 figuras com uma única mensagem cada: localização da área, fluxo metodológico, bandas (natural vs falsa-cor), fontes de referência, anatomia do patch, dobras espaciais, arquiteturas, termos da perda, painel qualitativo, métricas agregadas e pareadas, incerteza por unidade de análise, sensibilidade ao limiar, distribuição por patch, consistência entre dobras, área em hectares, dificuldade por densidade de café, painel de XAI e cartão-síntese;
  - até 8 tabelas com cabeçalhos em pt-br, interpretação em linguagem comum e hectares: dataset, protocolo (inclui inicialização dos modelos e seleção de época), glossário das métricas, desempenho, comparação pareada (ICs por blocos e dobras), sensibilidade ao limiar, área e relevância de XAI;
  - PDF vetorial e PNG de 300 dpi em `artifacts/monograph/<fonte>/figures/`, tabelas em CSV (`;`) e LaTeX, legendas prontas (`captions.tex`/`captions.md`) e inventário com fingerprint;
  - reutiliza as seleções determinísticas dos estágios 12–14 (mesmo talhão nas figuras qualitativas, nos mapas de erro e no XAI) e não retreina, não avalia e não recalcula métricas.

### Pacote compartilhado (`src/`) — construído junto das fases

- [x] `config.py` + `config.yaml`
- [x] `data/dataset.py` (dataset de patches, normalização, divisão por dobra e carregadores — estágio 09; pixels inválidos recebem rótulo `-1`), `data/augmentations.py` (aumentações geométricas determinísticas por época)
- [x] `data/mask_utils.py` (uma função por fonte de ground truth, com `year` próprio por fonte), `data/gee_client.py`
- [x] `data/mask_comparison.py` (diagnóstico comparativo de todas as fontes — estágio 03)
- [x] `data/source_decision.py` (registro da decisão manual da fonte — estágio 04)
- [x] `data/preprocessing.py` (alinhamento e normalização do composite por ano — estágio 05)
- [x] `data/patch_generation.py` (patches 512x512 por fonte + manifesto Parquet — estágio 06)
- [x] `data/spatial_split.py` (divisão espacial k-fold do manifesto por fonte — estágio 07)
- [x] `data/eda.py` (estatísticas de normalização + sanidade do dataset por fonte — estágio 08)
- [x] `data/emater_masks.py` (máscara vetorial da Emater — estágio 02)
- [x] `losses.py` (Dice + Focal + Boundary, com pesos de config.yaml; ignora pixels com rótulo `-1`)
- [x] `metrics.py` (IoU, F1, Precision, Recall com acumulador por época; ignora pixels com rótulo `-1`)
- [x] `figstyle.py` (estilo, dimensões em cm, PNG 300 dpi + PDF e paleta compartilhados por todas as figuras)
- [x] `evaluation.py` (inferência dos pesos por dobra, métricas por patch/dobra/agregadas, predições e histogramas de probabilidade persistidos e figura — estágio 11)
- [x] `thresholds.py` (precisão média, curva P×R e limiar calibrado leave-one-fold-out a partir dos histogramas de probabilidade)
- [x] `spatial_inference.py` (bootstrap de blocos espaciais, inversão de sinais, IC por dobras e Holm)
- [x] `comparative.py` (comparação U-Net vs SegFormer: testes por patch descritivos, inferência espacial, sensibilidade ao limiar, figuras e mapas de erro — estágio 12)
- [x] `synthesis.py` (tabelas CSV/LaTeX e figuras de síntese para a monografia — estágio 15)
- [x] `monograph.py` (figuras e tabelas didáticas com legendas prontas — estágio 17)
- [x] `release.py` (empacotamento e publicação do dataset e dos modelos no Hugging Face Hub — estágio 16)
- [x] `trainer.py` (protocolo de treino único, parametrizado pelo modelo — sem duplicação entre notebooks 09/10)
- [x] `models/unet.py`
- [x] `models/segformer.py` (SegFormer binário com adaptação 3→4 bandas e logits na resolução da entrada)
- [x] `xai/common.py` (seleção determinística de patches, carga normalizada, RGB e utilitários de fingerprint), `xai/gradcam.py` (Grad-CAM da U-Net — estágio 13), `xai/attention_rollout.py` (Attention Rollout do SegFormer — estágio 14)
- [x] `io.py` (detecção de plataforma + montagem do Drive + garantia/resolução da raiz `tcc/` + entrega do `src/` via espelho), `bootstrap.py` (entrega do `src/` ao runtime antes do import + gravação de `src/.tcc_commit`), `setup.py` (prólogo de runtime + `install_runtime_requirements` com reinício automático em divergência de ABI), `utils.py`
- [x] `tests/` (config, io, bootstrap, setup, utils, data/*, losses, metrics, evaluation, thresholds, spatial_inference, figstyle, comparative, synthesis, monograph, release, xai/gradcam, xai/attention_rollout, trainer e modelos — pytest)

## 8. Checklist de reprodutibilidade

- [x] Sementes fixadas (`python`/`numpy`/`torch`/`cuda`)
- [x] `uv.lock` commitado; dump do ambiente registrado por execução
- [x] Versões das bibliotecas de runtime pinadas na célula de dependências de cada notebook (`requirements-runtime.txt`) e registradas por execução (os ambientes padrão do Colab/Kaggle diferem)
- [x] Flags determinísticas do Torch ativadas (`cudnn.deterministic`, `benchmark=False`, `use_deterministic_algorithms`) e não-determinismo residual documentado
- [x] Notebooks commitados com outputs limpos (sem outputs de célula salvos)
- [x] Convenções estruturais dos notebooks validadas no CI (nomenclatura, markdown acima do código, outputs vazios)
- [x] Operações de armazenamento idempotentes: artefatos derivados são reutilizados somente com fingerprint/config hash coincidentes e regenerados no lugar quando mudam; baselines históricos são arquivados com sufixo `_v1`
- [x] Geração de patches determinística e sem sobreposição, com filtro por pixels válidos
- [x] Todo notebook resolve caminhos de entrada a partir de `src/config.py`
- [x] Notebooks agnósticos de plataforma: executam corretamente no Colab e no Kaggle (mesmo protocolo), sem caminhos/APIs hardcoded de plataforma
- [x] Todos os artefatos armazenados sob a raiz `tcc/` do Drive; notebooks criam a raiz e subpastas sob demanda
- [x] Split/perda/otimizador/métricas idênticos entre os dois modelos
- [x] Figuras com padrão único (`src/figstyle.py`): tamanho final de impressão, PNG 300 dpi + PDF vetorial, parâmetros fora de `config.yaml`
- [x] Inferência estatística adequada à dependência espacial (blocos e dobras); testes por patch tratados como descritivos
- [x] Guia de reprodutibilidade (`docs/REPRODUCIBILITY.md`), registro de decisões e limitações (`docs/DECISIONS.md`) e `CITATION.cff`

## 9. Decisões consolidadas e riscos em aberto

### Ground truth e dataset

- **Fonte de ground truth:** Emater 2018, escolhida manualmente no estágio `04` (decisão registrada em `ground_truth.chosen_source`).
- **Filtro de dataset:** `data.min_valid_fraction = 0.10`. Patches abaixo desse limiar são descartados; pixels inválidos remanescentes usam o rótulo `-1`, ignorado por perda e métricas.
- **Reuso de artefatos:** por fingerprint do manifesto + fingerprint do split + hash da configuração; dobras desatualizadas são retreinadas automaticamente. A avaliação (`11`) acrescenta o hash dos pesos da dobra ao fingerprint e reavalia quando qualquer um deles muda.
- **Correção de bbox/split:** o cálculo de `bbox` usava offset em pixels (em vez de `row/col * patch_size`), fazendo as bboxes se sobreporem e o split não ser espacialmente válido. Corrigido em `BBOX_SCHEMA_VERSION=1`/`SPLIT_SCHEMA_VERSION=2`; manifestos antigos são regenerados sem reenviar os patches.
- **Baseline:** o primeiro treino do U-Net (dataset sem filtro e antes da correção de bbox/split) foi preservado como `emater_v1`. Os metadados do dataset antigo estão em `data/processed/archive_v1/`, as figuras em `artifacts/figures/archive_v1/` e o `BASELINE.json` registra a limitação.

### Treinamento e determinismo

- **SegFormer (estágio 10):** `nvidia/mit-b1` via Hugging Face Transformers, com o mesmo `src/trainer.py` do U-Net. A primeira projeção é expandida de 3 para 4 bandas, preservando os pesos RGB e inicializando o quarto canal com a média dos três. A cabeça de segmentação é inicializada do zero (o checkpoint é de backbone ImageNet) e os logits em 1/4 de resolução são reamostrados bilinearmente para a entrada.
- **Determinismo do SegFormer:** o upsampling bilinear não tem backward determinístico no CUDA no PyTorch. Os estágios 10 e 11 usam `torch.use_deterministic_algorithms(True, warn_only=True)`, mantendo seeds/cuDNN e registrando a configuração efetiva do treino em `run.meta.json` (`deterministic_algorithms.warn_only = true`).

### Avaliação e comparação

- **Avaliação (estágio 11):** inferência dos pesos de cada dobra na validação espacial, com limiar fixo de 0,5 (mesmo de `src/metrics.py`) e pixels `-1` ignorados. Reporta métricas por patch, por dobra e o agregado *micro* (TP/FP/FN somados), além da média/desvio das métricas por dobra. Predições binárias, métricas por patch e histogramas de probabilidade (256 bins) ficam persistidos para o estágio 12.
- **Comparação (estágio 12):** emparelhamento das métricas por `patch_id`, validando referência, dobra e `coffee_ratio` comuns. A diferença é sempre SegFormer − U-Net. Reporta:
  - por patch (**descritivo**, pois os patches não são independentes): IC bootstrap de 95%, t pareado, Wilcoxon com Holm, d_z de Cohen, delta de Cliff e vitórias/empates;
  - **inferência principal** por blocos espaciais de 3×3 patches (bootstrap de blocos com 10.000 reamostragens, teste de inversão de sinais, Holm) e por dobras (IC t, n = 5; p exato mínimo 2/32), com sensibilidade ao tamanho do bloco (1–4);
  - sensibilidade ao limiar: AP, limiar calibrado nas demais dobras (leave-one-fold-out) e limiar ótimo (limite superior otimista), com a mesma inferência espacial sobre o IoU calibrado.

  Os mapas de erro usam patches representativos escolhidos deterministicamente (maior/menor diferença de IoU e maior/menor IoU médio, com desempate por `patch_id`). A análise é reutilizada apenas quando os fingerprints e os hashes dos pesos do estágio 11 coincidem.

### Explicabilidade

- **Grad-CAM (estágio 13):** usa os pesos da dobra de cada patch (sem vazamento entre treino e validação), a camada-alvo `encoders[-1]` do U-Net e a soma dos logits da classe café na região de referência (pixels de café válidos). A seleção de patches é determinística (maior/menor IoU, maior `coffee_ratio` e IoU mediano, com desempate por `patch_id`). O mapa é reamostrado bilinearmente e normalizado em [0,1] apenas sobre os pixels válidos (zero fora do AOI). Mapas, metadata com fingerprint e figura são persistidos e reutilizados apenas quando o resumo do estágio 11, os pesos das dobras e a configuração coincidem. O cálculo usa autograd sem atualizar pesos e funciona em GPU ou CPU.
- **Attention Rollout (estágio 14):** usa os pesos da dobra de cada patch (estágio 10) e o resumo do estágio 11. O rollout é restrito à última etapa do codificador hierárquico do SegFormer, única com atenção quadrada (`sr_ratio=1`). As cabeças são agregadas pela média, a identidade é somada (conexões residuais), cada linha é normalizada e as camadas da etapa são compostas por multiplicação matricial. Sem token CLS, a relevância de cada token é a média das linhas do rollout ponderada pela probabilidade predita de café (restrita aos pixels válidos), o que evita o acúmulo de relevância em *attention sinks*; o mapa é reamostrado bilinearmente e normalizado em [0,1] sobre os pixels válidos. A atenção é obtida com `output_attentions=True` em implementação `eager` (a `sdpa` não expõe atenções), sem atualizar pesos e apenas em forward. Mapas, metadata com fingerprint e figura são persistidos e reutilizados quando resumo do estágio 11, pesos das dobras e configuração coincidem; GPU é usada quando disponível, com fallback para CPU.

### Síntese e publicação

- **Síntese (estágio 15):** lê apenas artefatos vigentes (não retreina nem reavalia) e consolida tabelas em CSV e LaTeX e figuras para a monografia. O fingerprint cobre manifestos, resumos do estágio 11, digests das métricas/históricos de treino, comparação do estágio 12 e metadados/mapas de XAI; qualquer mudança regenera a síntese. A relevância de XAI é quantificada pela média do mapa normalizado dentro e fora da região de referência de café, por patch explicado.
- **Comunicação (estágio 17):** reescreve os artefatos técnicos em figuras e tabelas para leitores não técnicos. Os parâmetros editoriais (largura ABNT de 16 cm, 300 dpi, PDF+PNG) são constantes em `src/figstyle.py` (compartilhadas por todos os estágios com figuras), e não chaves de `config.yaml`: o hash do arquivo de configuração é o fingerprint dos artefatos de treino/avaliação, então qualquer acréscimo ali invalidaria os estágios 09–15. Cada figura tem um título em forma de conclusão, valores anotados e paleta segura para daltonismo; a área de café é apresentada em hectares na amostra de validação (não como estimativa regional); a seleção de talhões reaproveita os critérios determinísticos dos estágios 12–14, evitando exemplos diferentes entre capítulos. O fingerprint cobre manifesto, split, resumos do estágio 11, comparação do estágio 12 e metadados/mapas de XAI.
- **Publicação (estágio 16):** o dataset e os pesos são empacotados em um staging temporário (hardlink quando possível, cópia como fallback), sem duplicar artefatos no Drive, e enviados ao Hugging Face Hub com `upload_folder`. O `HF_TOKEN` é lido apenas de env/Secrets e autenticado no notebook. Os IDs dos repositórios derivam da conta e da fonte, com sobrescrita por `HF_DATASET_REPO`, `HF_UNET_REPO` e `HF_SEGFORMER_REPO`. A reutilização exige fingerprint de manifesto, split, pesos e configuração, além da presença dos arquivos remotos esperados; o `release.json` registra repos, commits e métricas.

### Infraestrutura e rastreabilidade

- **Dependências:** instalação centralizada em `src.setup.install_runtime_requirements()`, com reinício automático do kernel em divergência de ABI. Notebooks que usam Transformers (`10`, `11`, `14`) também chamam `src.setup.remove_incompatible_torchaudio()`: o ambiente do Kaggle pode trazer um `torchaudio` compilado para outra versão de CUDA, que impede o import do Transformers; como o projeto não usa áudio, o pacote é removido apenas quando não importa.
- **Rastreabilidade:** `commit_sha` vem do git local ou de `src/.tcc_commit`, gravado pelo bootstrap. O `run.meta.json` registra config hash, fingerprint do manifesto, configuração do modelo (`model_config`), estado do determinismo e o ambiente.

### Riscos em aberto

- **Fonte de ground truth** é o principal risco (MapBiomas 2025 vs AlphaEarth 2024 vs Emater 2018 — anos distintos). Cada fonte tem sua própria célula de integração, subpasta no Drive e conjunto de patches; a escolha da fonte de treino é uma decisão **manual** do pesquisador registrada na Fase 2 (estágio 04), antes de qualquer treino.
- **CRS/georreferenciamento** dos rótulos vs a grade do Sentinel (zona UTM para MG).
- **OAuth do GEE no Kaggle** (fluxo headless do `ee.Authenticate()` + persistência do token entre sessões) — validado no notebook `00`.
- **Montagem do Drive no Kaggle** (sem montagem nativa — Drive API via token OAuth `GDRIVE_TOKEN`/`GDRIVE_TOKEN_FILE` + cache local) — deve ser validada no notebook `00` antes de qualquer escrita. A abstração do `src/` isola isso do código dos notebooks.
- **Provisionamento de credenciais por plataforma** (Colab `userdata`/arquivo no Drive vs secrets do Kaggle vs variáveis de ambiente) — `io.py` e os notebooks leem credenciais uniformemente de variáveis de ambiente; validado no notebook `00`.
- **Latência e cota de I/O do Drive** em etapas de escrita pesada (geração de patches, checkpoints de treino) — mitigado por um cache de trabalho local no workspace da plataforma, com a raiz `tcc/` do Drive como alvo autoritativo.
- **Variante MiT** (b0–b2) balanceada contra a VRAM de T4/P100.
- **Pré-treino assimétrico** (U-Net do zero × SegFormer com codificador pré-treinado): confunde arquitetura e inicialização; o controle não foi executado.
- **Seleção da época na própria dobra de validação:** viés otimista, quantificado na tabela de treino da síntese; eliminá-lo exige partição adicional (retreino).
- **Ruído da referência:** a concordância entre as fontes (IoU 0,43–0,57) limita o teto das métricas, que medem concordância com a Emater e não verdade de campo.
- **Explicabilidade:** poucos recortes, métodos de naturezas distintas e sem avaliação de fidelidade.

As decisões e limitações são detalhadas em [`docs/DECISIONS.md`](docs/DECISIONS.md) e o passo a passo de reprodução em [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
