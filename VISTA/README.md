# Code implementation of VISTA



This repository is the official implementation of **VISTA** for few-shot hypergraph node classification. VISTA combines **Incidence-Risk Diagnosis (IRD)** and **Credibility-Mass Repair (CMR)** training branch.

## Requirements



We recommend Python 3.10 or later.

```
conda create -n vista python=3.10 -y
conda activate vista
```



Install a PyTorch build that matches your CPU/CUDA environment, and then install the remaining dependencies:

```
pip install -r requirements.txt
```



The main dependencies are:

```text
torch>=2.1,<3.0
torch-geometric>=2.3,<3.0
numpy>=1.24,<3.0
scikit-learn>=1.3,<2.0
```



### Benchmark datasets



| Name          | Command name               | # of nodes | # of hyperedges | # of classes | # of features |
| ------------- | -------------------------- | ---------- | --------------- | ------------ | ------------- |
| Cora          | `cora`                     | 2,708      | 1,579           | 7            | 1,433         |
| CiteSeer      | `citeseer`                 | 3,312      | 1,079           | 6            | 3,703         |
| PubMed        | `pubmed`                   | 19,717     | 7,963           | 3            | 500           |
| Coauthor-Cora | `coauthor_cora`            | 2,708      | 1,072           | 7            | 1,433         |
| Coauthor-DBLP | `coauthor_dblp`            | 41,302     | 22,363          | 6            | 1,425         |
| Cora-ML-Cite  | `cora_ml_cocitation`       | 2,995      | 1,691           | 7            | 2,879         |
| DBLP-Cite     | `dblp_citation_cocitation` | 17,716     | 12,723          | 4            | 1,639         |
| Amazon        | `amazon`                   | 3,124      | 2,090           | 5            | 111           |
| ModelNet40    | `ModelNet40`               | 12,311     | 12,311          | 40           | 100           |
| NTU2012       | `NTU2012`                  | 2,012      | 2,012           | 67           | 100           |

## Evaluation



To evaluate VISTA on Cora with the default 5-shot setting, run:

```
python main.py
```



### Evaluation arguments



| Argument                           | Description                                                  | Default             |
| ---------------------------------- | ------------------------------------------------------------ | ------------------- |
| `-d`, `--data`, `--dataset`        | Dataset to evaluate. Use `all` to evaluate every supported dataset. | `cora`              |
| `-k`, `--k`, `--shot`, `--shots`   | Number of labelled training nodes per class.                 | `5`                 |
| `--val`                            | Number of labelled validation nodes per class. Remaining labelled nodes are used for testing. | `10`                |
| `-r`, `--run`, `--runs`, `--seeds` | Number of independent random splits.                         | `5`                 |
| `--seed_start`                     | First random seed. Runs use seeds from `seed_start` to `seed_start + runs - 1`. | `0`                 |
| `--device`                         | Computation device, such as `auto`, `cpu`, `cuda:0`, or `cuda:1`. | `auto`              |
| `--split_policy`                   | Split policy: `auto`, `require`, or `regenerate`.            | `auto`              |
| `--data_dir`                       | Root directory containing the processed datasets.            | `data`              |
| `--split_dir`                      | Directory used to save and load train/validation/test splits. | `<data_dir>/splits` |
| `--output`                         | Directory used to save evaluation results.                   | `results`           |
| `--tag`                            | Optional suffix added to result filenames.                   | empty               |
