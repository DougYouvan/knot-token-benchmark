# Knot token benchmark

Can a model recognize a trefoil after the knot is redrawn, yet detect a change to a single crossing that turns it into an unknot? This repository contains a reproducible experiment by Douglas C. Youvan with ChatGPT, the signed crossing sequences, and predictions for every diagram.

![Trefoil in a ball and the radial projection onto its boundary](Trefoil_Boundary_Map.png)

The sphere illustrates how to construct a knot diagram by recording radial order where two strands project to the same point. The classifiers start with symbolic crossing records. The experiment measures how they use those records to distinguish two knot types. A gravitational entropy bound would require additional physical assumptions.

## Results

A pair counts as correct only if the classifier identifies both the trefoil and the unknot obtained by one crossing switch. Training used 1,000 pairs with 9, 11, 13, 15, or 17 crossings. Each test shadow was excluded from training, including relabelings, changes of starting point and reversals of traversal.

| Classifier input | Unseen shadows, 9–17 crossings | Longer diagrams, 23–31 crossings |
|---|---:|---:|
| Logistic regression on counts of 1–3 consecutive visits | 144 / 250 pairs (57.6%) | 165 / 500 pairs (33.0%) |
| Feed-forward neural network on full crossing sequences | 123 / 250 pairs (49.2%) | 58 / 500 pairs (11.6%) |
| One-split decision tree on 12 signed counts of crossing pairs | 250 / 250 pairs (100%) | 500 / 500 pairs (100%) |

The decision tree selected an established formula for the second coefficient of the Conway polynomial. Traverse the knot and look for pairs of crossings visited in the order A, B, A, B, with A first visited over and B first visited under. Add the product of the two crossing signs for each such pair. The sum is 1 on either trefoil and 0 on the unknot. The 12 supplied features include that count. The learned threshold was 0.5.

The tree correctly identified the three-crossing spherical example after any of the three individual crossing switches. Its binary classifier also labeled a five-crossing cinquefoil as a trefoil. The benchmark measures performance on the two stated knot classes. The measured differences reflect the specific input features and model architectures used in this run.

## Reproduce

Run from the repository root with Python 3.12. The recorded run used Python 3.12.16 on Linux, the versions in requirements.txt, fixed random seeds, and one numerical-library thread.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python knot_token_experiment.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The experiment prints the selected rule, diagram and pair scores, the single-switch checks, and the cinquefoil result. It regenerates `knot_token_predictions.csv` in the current directory. The SHA-256 of the deposited CSV is `79a9bc3ebe6f565210b2a5973758917d7c33237e79baeb4b07b7bfcf766d5f47`. The figure can be regenerated separately with `python plot_trefoil.py`.

## Data and controls

The CSV has 3,500 rows and 1,750 pairs. Each row describes a closed braid diagram. The generator starts with a trefoil whose marked crossing unknots it when switched. Braid moves and stabilizations generate more complicated representatives while preserving the single-switch correspondence. Mirrored trefoils are balanced by construction. Within each pair the crossing count, shadow, and absolute writhe agree. The experiment independently checks every generated diagram by counting Fox three-colorings. Trefoil diagrams admit 9 colorings and unknot diagrams admit 3, including constant colorings.

| CSV columns | Meaning |
|---|---|
| split, pair | Use together as the pair identifier. Splits are training, held-out, and longer. |
| label | 1 for a trefoil of either handedness, 0 for an unknot. |
| crossings, strands, writhe | Diagram crossing count, braid strand count, and sum of crossing signs. |
| word | Signed Artin generators of the braid, in order. |
| tokens | A traversal of the diagram. For instance, O2- indicates an overpass at crossing 2 with negative crossing sign. The two visits to the same crossing carry the same sign. |
| colors | Number of Fox three-colorings, used for verification. |
| selected_count | Signed pair count selected by the tree. |
| local_prediction, neural_prediction, pair_prediction | The three predicted labels, in the same order as the results table. |

The training and testing sets come from one diagram generator. The exact pair-count rule is known mathematically. The benchmark asks how well these particular classifiers use the available information when the test diagrams have new shadows or are longer.

## Prior work

- Michael Polyak and Oleg Viro (1994) give the Gauss diagram formula that explains the tree's result. [Gauss diagram formulas for Vassiliev invariants](https://doi.org/10.1155/S1073792894000486)
- Alexei Lisitsa and Alexei Vernitski (2022) study machine learning on Gauss codes with varying crossing assignments and knot colorability. [Using machine learning to detect non-triviality of knots via colorability of knot diagrams](https://aitp-conference.org/2022/abstract/AITP_2022_paper_27.pdf)
- Colin Adams and coauthors describe radial projection onto a sphere and give spherical diagrams for trefoils. [Planar and spherical stick indices of knots](https://arxiv.org/abs/1108.5700)
- James Halverson and Fabian Ruehle (2025) study machine learning from tokenized braid words. [Learning Topological Invariance](https://arxiv.org/abs/2504.12390)
