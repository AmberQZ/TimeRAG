# TimeRAG: Dual-View Temporal Modeling for Time-Sensitive Retrieval-Augmented Generation

Reference implementation of **TimeRAG**, a dual-view temporal knowledge framework for **Time-Sensitive Question Answering (TSQA)**.

TimeRAG is motivated by a simple observation: time-evolving corpora contain two heterogeneous temporal signals that should not be modeled as one:

- **Fact time** $\tau$: when a fact described in the content holds.
- **Knowledge currency** $t$: the temporal state of the document or knowledge source.

TimeRAG decouples these signals into a **Fact-Time Structural View** and a **Knowledge Currency View**, then jointly exploits both views to retrieve evidence that is historically consistent and aligned with the current knowledge state.

## Highlights

- **Dual-view temporal modeling:** separates fact occurrence time from source-level knowledge currency.
- **Fact-Time Guided Retrieval:** retrieves query-related temporal facts and propagates relevance over a heterogeneous graph.
- **Currency-Aware Evidence Selection:** prioritizes evidence consistent with the dominant knowledge state while suppressing outdated passages.
- **Evidence-Grounded Generation:** combines selected textual passages with structured temporal facts.
- **Training-free temporal retrieval:** does not require a temporally fine-tuned retriever.

## Method Overview

TimeRAG contains three components.

### 1. Temporal Knowledge Modeling

Given a time-evolving corpus $\mathcal{D}=\{d_i\}_{i=1}^{N}$, TimeRAG constructs

$$
\mathcal{G}_{\mathrm{temp}}=\langle \mathcal{G}_{\mathrm{ft}}, \mathcal{S}_{\mathrm{cur}}\rangle.
$$

#### Fact-Time Structural View

For each passage $c_i$, TimeRAG extracts temporally grounded quadruplets

$$
\mathcal{F}_i=\{(s_j,r_j,o_j,\tau_j)\}_{j=1}^{J}.
$$

The resulting heterogeneous graph $\mathcal{G}_{\mathrm{ft}}=(V,E)$ contains:

- entity nodes and passage nodes;
- temporal/relational edges between entities; and
- provenance edges connecting passages to their entities.

This view models **when facts hold** while preserving relational dependencies and source provenance.

#### Knowledge Currency View

The Knowledge Currency View records the latest observed source timestamp for each knowledge node:

$$
\mathcal{S}_{\mathrm{cur}}(v)=\text{latest observed time of }v.
$$

When new timestamped documents arrive, new entities and passages are added while existing currency states are updated. Historical facts remain available for temporal reasoning.

### 2. Dual-View Evidence Retrieval

#### Fact-Time Guided Retrieval

For a query $q$, TimeRAG:

1. retrieves candidate temporal facts $\mathcal{F}_{\mathrm{cand}}$;
2. filters them into query-related facts $\mathcal{F}_{\mathrm{rel}}$;
3. uses their subject and object entities as seed nodes; and
4. applies Personalized PageRank over $\mathcal{G}_{\mathrm{ft}}$ to obtain candidate passages $\mathcal{P}_{\mathrm{cand}}$.

#### Currency-Aware Evidence Selection

TimeRAG estimates a dominant knowledge-state anchor from the currency states of query-related entities. Candidate passages are then ordered by:

1. knowledge currency consistency;
2. source timestamp; and
3. structural relevance.

The top-ranked passages form the final evidence set $\mathcal{P}_{\mathrm{final}}$.

### 3. Evidence-Grounded Generation

The final answer is generated from the query, selected textual passages, and query-related temporal facts:

$$
a=\operatorname{LLM}(q,\mathcal{P}_{\mathrm{final}},\mathcal{F}_q,\mathcal{I}).
$$

Textual passages provide source-grounded semantic context, while structured temporal facts provide explicit relational and temporal constraints.

## Tasks and Datasets

TimeRAG is evaluated in two TSQA settings.

| Setting | Dataset | Questions | Documents / snapshots |
| --- | --- | ---: | ---: |
| Time-Situated QA | TimeQA | 2,613 | 3,159 documents |
| Time-Situated QA | TempReason | 5,397 | 2,721 documents |
| Time-Situated QA | ComplexTR | 312 | 112 documents |
| Present-Anchored QA | GrowOVER-QA | 1,207 | 4 timestamped snapshots |
| Present-Anchored QA | HoH | 3,000 | 6 timestamped snapshots |

- **Time-Situated QA** evaluates answers under an explicit historical context.
- **Present-Anchored QA** evaluates whether a system can identify currently valid knowledge and avoid outdated evidence.

The datasets are stored under:

```text
dataset/
├── time_situated_qa/
│   ├── TimeQA/
│   ├── TempReason/
│   └── ComplexTR/
└── present_anchored_qa/
    ├── growover-qa/
    └── hoh/
```

## Main Results

Using a consistent Llama-3.1-8B-Instruct and Contriever backbone, the current paper reports:

- an average **F1 improvement of 8.7 percentage points** over the strongest baseline on Time-Situated QA; and
- an average **22.0-point improvement in relevant-evidence Hit@1** on Present-Anchored QA.

TimeRAG also provides a favorable accuracy-efficiency trade-off through compact temporal fact modeling and efficient structural retrieval.

## Repository Structure

```text
QATimeRAG/
├── dataset/
│   ├── present_anchored_qa/              # GrowOVER-QA and HoH
│   └── time_situated_qa/                 # TimeQA, TempReason, and ComplexTR
├── src/timerag/
│   ├── information_extraction/           # Temporal quadruplet extraction
│   ├── embedding_model/                  # Contriever and alternative embedding backends
│   ├── embedding_store.py                # Passage, entity, and fact embedding stores
│   ├── prompts/                          # Extraction, filtering, linking, and QA prompts
│   ├── evaluation/                       # Retrieval and answer metrics
│   ├── llm/                              # OpenAI-compatible and local LLM backends
│   ├── rerank.py                         # Query-related temporal fact filtering
│   ├── TimeRAG.py                        # Indexing, dual-view retrieval, and generation
│   └── StandardRAG.py                    # Dense-retrieval baseline
├── time_situated_indexing.py             # Index TimeQA, TempReason, and ComplexTR
├── time_situated_retrievalqa.py          # Time-Situated QA evaluation
├── present_anchored_indexing.py           # Timestamp-ordered incremental indexing
└── present_anchored_retrievalqa.py        # Present-Anchored QA evaluation
```

## Environment

### Recommended Setup

- Python 3.9+
- Linux with a CUDA-enabled GPU
- NVIDIA RTX 4090 or a comparable GPU for reproducing the paper configuration
- An OpenAI-compatible LLM endpoint, such as a vLLM server

Create and activate an environment:

```bash
conda create -n timerag python=3.10 -y
conda activate timerag
```

Install the core dependencies:

```bash
pip install \
  torch transformers sentence-transformers vllm outlines \
  python-igraph numpy pandas openai tiktoken tqdm \
  pydantic filelock tenacity httpx packaging requests \
  boto3 litellm gritlm
```

The current research code imports multiple model backends eagerly. Install the full dependency set above even if the paper configuration only uses Contriever and an OpenAI-compatible LLM endpoint.

From the repository root, expose the source package:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"
```

## Configuration

The four experiment entry points instantiate `BaseConfig` directly. Before running an experiment, edit the corresponding script and verify at least:

```python
config = BaseConfig(
    save_dir="Baseline_output/<dataset>",
    llm_name="Llama-3.1-8B-Instruct",
    llm_base_url="http://localhost:28000/v1",
    embedding_model_name="/path/to/facebook/contriever",
    retrieval_top_k=50,
    linking_top_k=20,
    max_qa_steps=3,
    qa_top_k=5,
)
```

Important options include:

| Option | Purpose |
| --- | --- |
| `save_dir` | Stores indexes, caches, logs, and evaluation results |
| `llm_name` | Model name exposed by the LLM endpoint |
| `llm_base_url` | OpenAI-compatible API base URL |
| `embedding_model_name` | Local path or supported embedding backend name |
| `openie_mode` | Online or offline temporal quadruplet extraction |
| `linking_top_k` | Number of candidate temporal facts retrieved for linking |
| `retrieval_top_k` | Number of candidate passages considered during retrieval |
| `damping` | Personalized PageRank damping factor |
| `qa_top_k` | Number of final passages supplied to generation |
| `force_openie_from_scratch` | Recomputes temporal fact extraction |
| `force_index_from_scratch` | Rebuilds the index instead of loading cached artifacts |

## Reproducing the Paper Pipeline

Run all commands from `QATimeRAG/`.

### 1. Time-Situated QA

Index the three Time-Situated datasets:

```bash
python time_situated_indexing.py
```

Select the target dataset in `time_situated_retrievalqa.py`, update its question-file path to the local `dataset/time_situated_qa/<dataset>/Question.json`, and run:

```bash
python time_situated_retrievalqa.py
```

The paper configuration uses:

- 512-token passages with zero overlap;
- $K=20$ retrieved temporal facts;
- LLM filtering over the top 10 fact candidates; and
- the top 5 passages plus 20 temporal quadruplets for generation.

### 2. Present-Anchored QA

Choose `hoh` or `growover-qa` in the indexing script. Documents are grouped and indexed in source-timestamp order:

```bash
python present_anchored_indexing.py
```

Select the same dataset in the retrieval script and run:

```bash
python present_anchored_retrievalqa.py
```

The paper configuration uses the top 3 selected passages for Present-Anchored generation to emphasize current information validity.

## Outputs

Experiment artifacts are written under the configured `save_dir`, typically:

```text
Baseline_output/<dataset>/
├── ... index and cache files ...
├── info.json
└── results/
    └── <llm_name>_results.json
```

Depending on the task, the saved results contain:

- relevant-evidence retrieval metrics;
- outdated-evidence retrieval metrics;
- answer Accuracy, Recall, F1, and Exact Match; and
- indexing time and token statistics.

## Paper Reproduction Settings

The current paper uses:

| Item | Setting |
| --- | --- |
| LLM backbone | Llama-3.1-8B-Instruct |
| Embedding model | Contriever |
| Generation temperature | 0 |
| Passage length | 512 tokens |
| Passage overlap | 0 |
| Temporal fact retrieval depth | 20 |
| Fact candidates after filtering | 10 |
| Time-Situated generation context | 5 passages + 20 quadruplets |
| Present-Anchored generation context | 3 passages |
| Hardware | NVIDIA RTX 4090 |

## Research-Code Notes

- The entry scripts are experiment drivers rather than a command-line interface; dataset names and model paths are edited in the scripts.
- `time_situated_retrievalqa.py` currently contains an environment-specific absolute question path. Replace it with the corresponding path under `dataset/time_situated_qa/`.
- Keep the dataset name and `save_dir` consistent between indexing and retrieval so that the correct index is loaded.
- Present-Anchored corpora must contain `last_modified_time` and `evidence` fields; their question files additionally use `question`, `answer`, `evidence`, and `old_text`.
- Time-Situated corpus items use a `context` field, while question items use `question` and `answer`.

## Citation

Citation metadata will be added after publication.
