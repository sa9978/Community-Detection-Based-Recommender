# Community Detection in Graphs with Neural Networks for Recommender-System Experiments

Experimental code accompanying my B.Sc. thesis, *Community Detection in Graphs with Neural Networks and its Application in Recommender Systems* (Amirkabir University of Technology, 2024). The repository studies graph community detection on attributed graphs and contains exploratory, community-aware node-ranking experiments.

## Scope

The verified entry point runs one of three community-detection implementations on a PyTorch Geometric dataset:

- **SEComm**: a self-expressive, contrastive GNN pipeline. This is the primary implementation and the source of the recorded results below.
- **NOCD**: a Bernoulli--Poisson overlapping-community model.
- **VGAER**: a variational graph autoencoder experiment using modularity-related reconstruction.

`aggregator.py`, `cd_ngcf.py`, `ngcf.py`, `recommendation.py`, and `recommendation_lighter.py` are thesis-era exploratory scripts for community-aware feature aggregation and node-to-node ranking. They are not a validated end-to-end recommender benchmark and no downstream recommendation improvement is claimed here.

## Implementation and provenance

My original work is the integration and experiment framework: dataset loading, the SEComm training orchestration and configuration, community export, the CNN/MLP feature aggregation prototype, and the ranking experiment scripts. The model implementations draw on and adapt the research codebases cited in [References](#references); they should not be represented as a from-scratch implementation of those algorithms.

```text
main.py                         CLI for community-detection experiments
data_loader.py                  PyTorch Geometric dataset selection
CD_models/SEComm_train.py       SEComm training orchestration and metrics export
CD_models/NOCD_train.py         NOCD experiment runner
CD_models/VGAER_train.py        VGAER experiment runner
CD_models/SEComm/config.yaml    SEComm settings per supported dataset
aggregator.py                   Community-aware feature aggregation prototype
cd_ngcf.py, ngcf.py             Node-ranking experiments
recommendation*.py              Additional ranking prototypes
RESULTS.md                      Recorded SEComm results
```

## Installation

Use Python 3.11 in an isolated environment. Install a PyTorch build appropriate for your operating system and CUDA version first; PyTorch Geometric extensions must be compatible with that build. Then install the repository dependencies:

```bash
git clone https://github.com/sa9978/Community-Detection-Based-Recommender.git
cd Community-Detection-Based-Recommender
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2
python3 -m pip install -r requirements.txt
```

The code downloads public PyTorch Geometric datasets on first use into `Data/`, which is ignored by Git. For a CUDA-specific installation, follow the version matrix in the [PyTorch Geometric documentation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) rather than mixing arbitrary wheel versions.

## Run a community-detection experiment

```bash
mkdir -p Communities
python3 main.py --method secomm --dataset cora
```

Supported dataset identifiers are `cora`, `citeseer`, `pubmed`, `lastfmasia`, `amazon_photos`, `amazon_computers`, `coauthor_cs`, and `coauthor_physics`. SEComm configuration is available for all of them. `vgaer` only defines hyperparameters for `cora` in its runner, so other datasets are not currently supported by that script.

On a successful SEComm run, the runner writes checkpoints under `Saved_Models/<dataset>/`, community labels under `Communities/`, TensorBoard logs under `runs/`, and metrics under `Metrics/`. Create `Communities/` before running any method, because the scripts write to it without creating it:

```bash
mkdir -p Communities
python3 main.py --method nocd --dataset cora
```

The aggregation and ranking scripts have fixed Cora/SEComm settings and require generated `Communities/` and `ProcessedFeatures/` files. They are retained for reproducibility of the exploratory work, but are not exposed as a parameterized pipeline. In particular, `cd_ngcf.py` currently calls its evaluator without the required dataset-name argument; it will need a small code fix before it can complete a run.

## Recorded results

The following SEComm values are preserved from the original experiments in [RESULTS.md](RESULTS.md). They are community-detection scores, not recommendation metrics; they have not been re-run in this audit.

| Dataset | Accuracy | NMI | Macro F1 |
| --- | ---: | ---: | ---: |
| Cora | 0.7312 | 0.5192 | 0.7236 |
| CiteSeer | 0.6679 | 0.3912 | 0.5786 |
| PubMed | 0.6891 | 0.2978 | 0.6848 |
| LastFMAsia | 0.3974 | 0.4763 | 0.3079 |
| Amazon Computers | 0.4374 | 0.4776 | 0.4111 |
| Coauthor CS | 0.2389 | 0.0246 | 0.0457 |
| Coauthor Physics | 0.4934 | 0.4679 | 0.4510 |

Metric calculation is implemented in `CD_models/SEComm_train.py` and `CD_models/SEComm/utils.py`.

## Reproducibility and limitations

- `requirements.txt` pins several Python packages but does not pin `torch`; pin a tested Python/PyTorch/CUDA platform in a lockfile or Conda environment export before attempting a reproduction.
- Random seeds are configured for SEComm, but the repository does not enable deterministic PyTorch execution or record hardware/software metadata with each run.
- The model runners have dataset-specific assumptions. NOCD, VGAER, and the ranking scripts have not been verified by an automated test suite in this audit.
- Generated datasets, checkpoints, logs, metrics, and community files are intentionally ignored. Record commands, commits, seeds, and exported metrics with any future result.

## Suggested GitHub metadata

**Description:** Community detection with GNNs and exploratory community-aware ranking experiments for a B.Sc. thesis.

**Topics:** `graph-neural-networks`, `community-detection`, `recommender-systems`, `pytorch`, `pytorch-geometric`, `representation-learning`, `bachelor-thesis`

## References

- [SEComm](https://github.com/sambaranban/SEComm)
- [NOCD](https://github.com/shchur/overlapping-community-detection)
- [VGAER](https://github.com/ChenyangQiu/VGAER)
- [NGCF](https://github.com/xiangwang1223/neural_graph_collaborative_filtering)
- [LightGCN](https://github.com/gusye1234/LightGCN-PyTorch)
- [DGL PinSAGE example](https://github.com/dmlc/dgl/tree/master/examples/pytorch/pinsage)

## Citation

```bibtex
@thesis{rouhani2024community,
  title  = {Community Detection in Graphs with Neural Networks and its Application in Recommender Systems},
  author = {Rouhani, Sara},
  school = {Department of Computer Engineering, Amirkabir University of Technology},
  year   = {2024},
  type   = {Bachelor's Thesis}
}
```
