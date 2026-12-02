# Efficient Optimization of Sparse Boolean Rule Networks using Mixed Integer Linear Programming: code and data

Supplementary material for

> T. Pammer, J. Fürnkranz and M. Sinnl. *Efficient Optimization of Sparse Boolean Rule Networks using Mixed Integer
> Linear Programming.* Submitted to Transactions on Graph Data and Knowledge (TGDK).

This repository contains our MILP approach (`Milp` in the tables of the paper) and the cross-validation folds of all
datasets, so that every result of our approach in the paper can be reproduced. The compared algorithms (`Ripper`,
`Cart`, `Lord`) are available in [pyrulearn](https://github.com/FAW-JKU/pyrulearn). 

## Contents

| File | Purpose |
|---|---|
| `milp_rule_learning.py` | The MILP models; learns and evaluates a rule network on one train/test fold. |
| `run.sh` | Runs one dataset of the paper: 10 folds × 10 seeds, with the settings of the paper. |
| `summarize_results.py` | Mean test accuracy over the folds and its mean and SD over the seeds (called by `run.sh`). |
| `data.tar.xz` | The binarized folds of all datasets (unpacked into `data/`). |
| `requirements.txt` | Python packages. |

## Installation

Requirements: Linux or macOS, Python ≥ 3.11 (the paper used 3.13.3) and a [Gurobi](https://www.gurobi.com) licence
(free for academic use; the paper used Gurobi 12.0.3).

```bash
git clone https://github.com/ThmsPmmr/opt_rule_net_MILP && cd opt_rule_net_MILP
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
tar -xJf data.tar.xz            # -> data/
```

## Quick start

One fold with one seed (about a second):

```bash
python milp_rule_learning.py --train data/binary/monk-1/monk-1_train_01.csv \
    --test data/binary/monk-1/monk-1_test_01.csv --time_limit 30 --seed 111
```

The output shows RIPPER's rules, the resulting number of rules per class, the Gurobi log and the learned rules:

```
rules:
    IF attr1=three AND attr2=three THEN class = True
    IF attr5=one THEN class = True
    IF attr1=one AND attr2=one THEN class = True
    IF attr1=two AND attr2=two THEN class = True
    ELSE class = False
training accuracy 1.0000, test accuracy 1.0000, 4 rules with 7 conditions, optimal, MIP gap 0.00 %
```

`python milp_rule_learning.py --help` lists all options; their defaults are the settings of the paper.

## Reproducing the results of the paper

`./run.sh DATASET` runs all 10 folds of a dataset, each with the Gurobi seeds 111–120, in parallel (one core per run;
`--jobs N` limits the number of parallel runs) and prints the mean test accuracy over the folds, averaged over the
seeds, with its standard deviation over the seeds: the `Milp` and SD columns of the tables.

| Paper | Commands | Time limit per run |
|---|---|---|
| Table: binary datasets | `./run.sh breast`, `car-evaluation`, `kr-vs-kp`, `monk-1`, `monk-2`, `monk-3`, `mushroom`, `tic-tac-toe`, `vote`, `compas`, `sick`, `titanic` | as in the table (30 to 7200 s), set by `run.sh` |
| Table: multiclass datasets | `./run.sh anneal`, `balance-scale`, `cmc`, `soybean`, `vehicle`, `vowel` | as in the table (300 to 7200 s) |
| Table: basic vs. advanced MILP | `./run.sh d01 --model basic --time_limit 120`, … for `d01`–`d20`, the models `basic`, `advanced`, `aggregated`, `sparse` and the time limits 120 and 300 | 120 or 300 s |
| Table and figures: RIPPER initialization and variable reduction | `./run.sh adult --time_limit 300 --cold_start` (row "No"), `./run.sh adult --time_limit 300 --warm_start_dropout 0.9`, `./run.sh waveform …`, for the time limits 300, 600, 900, 1800, 3600, 7200 (adult also 14400) and the dropout rates 0, 0.3, 0.5, 0.7, 0.9 | 300 to 14400 s |

For example, the whole binary table and the comparison of the formulations:

```bash
for d in breast car-evaluation kr-vs-kp monk-1 monk-2 monk-3 mushroom tic-tac-toe vote compas sick titanic; do
    ./run.sh $d
done
for d in d{01..20}; do for m in basic advanced aggregated sparse; do for t in 120 300; do
    ./run.sh $d --model $m --time_limit $t
done; done; done
```

A dataset takes at most time limit × 100 CPU seconds (e.g. breast: 8.3 CPU hours); many runs finish earlier when
Gurobi proves optimality. `--seeds 1` runs only seed 111. Since the runs stop at a time limit, the solutions depend on
the speed of the machine, and the results can differ slightly from the paper (an AMD EPYC 7543, one core per run).
For waveform with the dropout rate 0.3, the paper reports for 300 to 3600 s the solutions the 7200-s runs had at these
times; with one thread, Gurobi's search does not depend on the time limit, so these are the results of separate runs
with these time limits.

## How it works

### Notation

n training examples k with d binary features; m = 2d conditions i: the features (i ≤ d) and their negations (i + d);
x_ki ∈ {0, 1}; M_k = {i : x_ki = 0} = the conditions that are false in example k (|M_k| = d); ℓ rules j.
Variables: w_ij = 1 if condition i is part of rule j, h_kj = 1 if rule j fires on example k, e_k = 1 if example k
is misclassified. A rule fires iff none of its conditions is in M_k. Every model minimizes

  Σ_k e_k + λ·√n/√m · Σ_ij w_ij        (λ = `--alpha`)

Using condition 1 together with its negation makes a rule unsatisfiable, i.e. switches it off; all other
pairs are forbidden: w_ij + w_(i+d)j ≤ 1 for i ≥ 2 (in `basic` for all i).

### Formulations (`--model`)

| Model | Function | Constraints |
|---|---|---|
| `basic` (Sec. 4.1) | `solve_basic_milp` | binary w, h, ŷ, e for all examples: Σ_{i∈M_k} w_ij ≥ 1 − h_kj; w_ij ≤ 1 − h_kj for i ∈ M_k (one row per condition); h_kj ≤ ŷ_k ≤ Σ_j h_kj; e_k ≥ ŷ_k − y_k and e_k ≥ y_k − ŷ_k |
| `advanced` (Sec. 4.2) | `solve_advanced_milp(aggregated=False)` | h only for positive examples, h and e continuous: positive k: e_k ≥ 1 − Σ_j h_kj and w_ij ≤ 1 − h_kj for i ∈ M_k; negative k, every rule j: e_k ≥ 1 − Σ_{i∈M_k} w_ij |
| `aggregated` (Sec. 4.3) | `solve_advanced_milp(aggregated=True)` | as `advanced`, h and e binary, one firing row per positive k and rule j: Σ_{i∈M_k} w_ij / \|M_k\| + h_kj ≤ 1 |
| `sparse` (Sec. 4.4) | `solve_decision_list_milp` with one class, `complement_pairs`, `fractional_rows` | `aggregated`, with every sum Σ_{i∈M_k} w_ij written in the shortest of three equal forms: directly, S_j + Σ_{f≤d: x_kf=1} D_fj or S̄_j − Σ_{f≤d: x_kf=0} D_fj, where S_j = Σ_{f≤d} w_fj, S̄_j = Σ_{f≤d} w_(f+d)j, D_fj = w_(f+d)j − w_fj. Same optimum and LP bound, fewer nonzeros |
| `milp` (Sec. 5, the comparison tables) | `solve_decision_list_milp` | classes c_1, …, c_C in RIPPER's order (rarest first; on binary data the positive class first), a block L_p of rules for every class except the default class c_C. Example k of class c_p: e_k ≥ 1 − Σ_{j∈L_p} h_kj (p < C); \|B_kj\|·h_kj + Σ_{i∈B_kj} w_ij ≤ \|B_kj\| for j ∈ L_p (B_kj = the free conditions in M_k: the aggregated row times \|B_kj\|); e_k ≥ 1 − Σ_{i∈M_k} w_ij for every rule j of an earlier class. On binary data the sums use the complementary pairs as in `sparse` |

`solve_decision_list_milp` also applies three exact reductions: identical examples of the same class form one row
whose e_k counts as often as the examples; a weight is fixed to 0 if its condition is false on all examples of the
rule's class or true on all examples (never for the switch-off pair); a firing row without a free condition in M_k is
left out (the rule fires there anyway). On noisy data, o_j ≤ w_1j,
o_j ≤ w_(1+d)j and the term −2λ·√n/√m·Σ_j o_j make switched-off rules free.

### Settings of the paper (defaults of `milp_rule_learning.py`)

- **Rules per class** (Sec. 5.2), decided per training fold from RIPPER's r rules for the class: fewer than 500 training
  examples → r; binary data on which RIPPER underfits (training accuracy more than 2 percentage points below the best
  possible one on consistent data, or at least 7.5 points below it on any data) → 20 rules, or 40 for more than 65
  binary features; otherwise r + max(1, ⌈0.5·r⌉). A class without a RIPPER rule gets no rule.
- **Regularization** (Sec. 5.2): λ = 0.06. If more than 3 % of the training examples cannot be classified correctly by any
  classifier (inconsistency rate: in each group of examples with identical features, those whose label is not the most
  frequent one of the group), λ = 0.2 and switched-off rules are free.
- **Warm start** (Sec. 7, `--warm_start_dropout D`): exactly r rules per class; the solver starts from RIPPER's rules, and a
  random share D of the weights that RIPPER does not use is fixed to 0 (variable reduction). Regularization as above:
  adult is noisy (λ = 0.2, switched-off rules free), waveform is not (λ = 0.06). The row "No" (no warm start,
  `--exact_ripper_rules`, set by `run.sh … --cold_start`) also uses exactly r rules per class.
- `basic`, `advanced`, `aggregated` and `sparse`: 20 rules for the positive class, no RIPPER.

### Functions of `milp_rule_learning.py`

| Function | Purpose |
|---|---|
| `load_fold` | reads a training and a test CSV file, adds the negated features (`with_negations`) |
| `count_consistent_examples` | the most training examples any classifier can classify correctly (gives the inconsistency rate and the best possible training accuracy) |
| `positive_label` | the label True / 1 of binary data |
| `rule_fires`, `predict_rule_network`, `predict_decision_list` | which rules fire; prediction of a rule network (positive iff a rule fires) and of a decision list (first class with a firing rule, else the default class) |
| `used_rules`, `print_rules` | the distinct rules that are not switched off (their conditions are the model size); prints them |
| `fit_ripper` | RIPPER (pyrulearn's Pypper, random state 111) |
| `ripper_rule_matrix` | RIPPER's rules as a weight matrix w, padded with switched-off rules |
| `rules_per_class` | the number of rules per class (settings above) |
| `warm_start_dropout_mask` | the weights fixed to 0 for the variable reduction |
| `new_model`, `solver_info` | Gurobi model with time limit, seed, threads (default 1) and feasibility tolerance 1e-9; status, objective, bound, gap, runtime |
| `solve_basic_milp`, `solve_advanced_milp`, `solve_decision_list_milp` | the formulations above; return w (and the class of each rule) |
| `main` | one run: data, inconsistency rate and λ, RIPPER and rules per class, MILP, accuracies, JSON result |

## Data

`data.tar.xz` unpacks into `data/<group>/<dataset>/<dataset>_train_NN.csv` and `<dataset>_test_NN.csv` (10 folds):

| Group | Datasets |
|---|---|
| `binary` | breast, car-evaluation, compas, kr-vs-kp, monk-1, monk-2, monk-3, mushroom, sick, tic-tac-toe, titanic, vote, adult |
| `multiclass` | anneal, balance-scale, cmc, soybean, vehicle, vowel, waveform |
| `artificial` | d01–d20 |

The features are 0/1 and the label is in the last column. All methods in the paper used these folds.

- **Benchmark datasets:** from the [UCI repository](https://archive.ics.uci.edu), except compas and Titanic, which come
  from [OpenML](https://www.openml.org) (the original data can also be loaded with pyrulearn's dataset catalogue,
  `pyrulearn.experiments.catalog`). The attributes were discretized with Fusinter and then binarized; a missing value
  is 0 in every binary feature of its attribute. car-evaluation is binarized as "most frequent class or not".
- **Artificial datasets:** from Beck & Fürnkranz (2021), 10 binary features and 1024 examples each, numbered by the
  random seed of their generation: d01 = 5, d02 = 16, d03 = 19, d04 = 24, d05 = 36, d06 = 44, d07 = 53, d08 = 57,
  d09 = 60, d10 = 65, d11 = 68, d12 = 69, d13 = 70, d14 = 81, d15 = 82, d16 = 85, d17 = 89, d18 = 107, d19 = 112,
  d20 = 118. Folds: stratified, `random_state` 456.

## Output

`run.sh` writes into `results/<dataset>_<model>_<time limit>s[_dropout<D> | _cold]/`:

- `foldNN_seedS.log`: the complete output of one run (RIPPER, Gurobi log, learned rules);
- `foldNN_seedS.json`: its results: `test_accuracy`, `train_accuracy`, `n_rules_used`, `n_conditions` (conditions of the
  distinct rules that are not switched off), `rules_per_class`, `alpha`, `noisy`, `inconsistency_rate`, `status`,
  `objective`, `bound`, `mip_gap`, `runtime_s`, `ripper_test_accuracy`;
- `summary.csv`: per seed the means over the folds.

Repeating a command skips the runs that have a JSON file already, so an interrupted dataset can be resumed.

## Citation

```bibtex
@unpublished{pammer2026sparse,
  title   = {Efficient Optimization of Sparse Boolean Rule Networks using Mixed Integer Linear Programming},
  author  = {Pammer, Thomas and F{\"u}rnkranz, Johannes and Sinnl, Markus},
  note    = {Submitted to Transactions on Graph Data and Knowledge},
  year    = {2026}
}
```

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets are derived from public sources (UCI repository,
OpenML, Beck & Fürnkranz 2021) and remain under their original licences.
