# Data provenance

## Source

| | |
|---|---|
| Dataset | AI4I 2020 Predictive Maintenance Dataset |
| Repository | UCI Machine Learning Repository |
| Page | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| DOI | [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode), as stated on the UCI page |
| Paper | S. Matzka (2020), "Explainable Artificial Intelligence for Predictive Maintenance Applications", AI4I 2020 |
| Nature | Synthetic. Not measurements from real machines. |
| Downloaded | 2026-12-10 |

Attribution: this project uses the AI4I 2020 Predictive Maintenance Dataset by
Stephan Matzka, published by the UCI Machine Learning Repository under CC BY 4.0.
Column names are changed to snake case; values are not edited.

**What carries this attribution.** The dataset is not redistributed in this
repository. Material derived from it is: the recorded results in `docs/results/`
(metrics, reference histograms, a dataset manifest with the source URL and hashes),
the model's decision trees and training ranges exported for the static dashboard,
and the figures in the documentation. These are shared under CC BY 4.0 terms with
the attribution above, and the MIT licence on the project's own code does not
change that. The simulator generates new rows from the dataset's published failure
rules; those rows are not UCI data.

## Fingerprints

| File | SHA-256 |
|---|---|
| `ai4i2020.zip` (522,170 bytes) | `f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252` |
| `ai4i2020.csv` inside it | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |

The archive hash is pinned in [`configs/data.toml`](../configs/data.toml).
`mlpl ingest` refuses a file that does not match. The dataset is not committed to
Git; ingestion downloads it once into `data/`.

## What is in it

10,000 rows, no missing values, no duplicate rows, 339 failures (3.39%).

| Used as input | Kept out of the model |
|---|---|
| `type` (L, M, H) | `udi`, `product_id`: identifiers |
| `air_temperature_k` | `twf`, `hdf`, `pwf`, `osf`, `rnf`: flags that describe the outcome |
| `process_temperature_k` | |
| `rotational_speed_rpm` | |
| `torque_nm` | |
| `tool_wear_min` | |

Target: `machine_failure`. Inputs are chosen by an allow-list
(`features.select_features`), so a new column cannot slip in.

## How the labels were generated

The UCI description gives rules for the failure modes. They were checked row by
row against the file (`simulation.audit`):

| Mode | Documented rule | What the file shows |
|---|---|---|
| Heat dissipation (`hdf`) | temperature difference below 8.6 K and speed below 1380 rpm | 115 flags, rule matches every row |
| Power (`pwf`) | torque × speed (rad/s) below 3500 W or above 9000 W | 95 flags, rule matches every row |
| Overstrain (`osf`) | tool wear × torque above 11,000 (L), 12,000 (M), 13,000 (H) | 98 flags, rule matches every row |
| Tool wear (`twf`) | random, at a wear of 200 to 240 minutes | 46 flags, at 198 to 253 minutes |
| Random (`rnf`) | 0.1% chance whatever the conditions | 19 flags (described as 5); 18 of them are not marked as failures |

Nine rows are marked as failed with no failure mode. The UCI page also states the
number of features inconsistently (6 and 14).

## What this means for the model

- Three of the five modes are deterministic functions of the inputs. A good model
  has largely recovered published rules from samples. This is not evidence that it
  would work on real equipment.
- Tool-wear and random failures are partly or wholly chance, so no model can
  predict all failures.
- A row has no time stamp and no later outcome. The task is to classify failure
  under the recorded conditions, not to forecast it.
- `udi` is a row number. It is not treated as time.

## Row order

The temperature columns are strongly autocorrelated along the file: air
temperature correlates 0.999 with the next row and 0.811 with the row 500 places
later; speed and torque do not (about 0.00). This is consistent with temperatures
generated as a random walk. Random row splits would put near-identical
neighbours on both sides, so splits use whole blocks of 100 rows. Cross-validated
PR AUC on development rows shows the effect:

| Split scheme | Pooled PR AUC |
|---|---|
| Random rows | 0.818 |
| Blocks of 100 rows | 0.782 |
| Five contiguous segments | 0.619 |

The last scheme asks the model to handle temperature ranges it has not seen.
See [evaluation.md](evaluation.md).
