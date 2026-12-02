"""Sparse Boolean rule networks learned with mixed integer linear programming (MILP), on one train/test fold.

Code of the paper
    T. Pammer, J. Fürnkranz and M. Sinnl. Optimizing Sparse Boolean Rule Networks using Mixed Integer Linear
    Programming. Transactions on Graph Data and Knowledge (TGDK), 2026.

A rule network has one hidden layer of rules. A rule is a conjunction of conditions, i.e. of binary features or
their negations, and it fires on an example if all its conditions are true. The network is learned by an MILP
that minimizes the number of training errors plus a penalty for every condition:

    errors + alpha * sqrt(n_examples) / sqrt(n_conditions_available) * number of conditions used.

Models (--model):
    milp        the approach of the comparison tables (default). Every class except a default class gets its own
                block of rules, and the rules form a decision list (the rules of an earlier class win), so binary
                and multiclass data use the same model. The firing constraints are aggregated; on binary data the
                sums of missing conditions are shortened via complementary feature pairs. The number of rules per
                class comes from RIPPER (see rules_per_class), and noisy training data get a larger alpha
                (see main). --warm_start_dropout starts the solver from RIPPER's rules (Section 7).
    basic       the basic MILP (Section 4.1)                                      } binary data, positive class
    advanced    the advanced MILP, one firing constraint per missing condition    } True / 1, --n_rules rules:
    aggregated  the advanced MILP with aggregated firing constraints              } the formulation comparison
    sparse      aggregated, shortened via complementary feature pairs             } on the artificial datasets

Input: a training and a test CSV file with 0/1 features and the class label in the last column.
Output: the Gurobi log and the learned rules on stdout, the results as JSON (--result).

Example:
    python milp_rule_learning.py --train data/binary/monk-1/monk-1_train_01.csv \\
        --test data/binary/monk-1/monk-1_test_01.csv --time_limit 30 --seed 111
"""

import argparse
import json
import math

import numpy as np
import pandas as pd
import scipy.sparse as sp
from gurobipy import GRB, Model, quicksum
from pyrulearn import DataSpec, HorizontalBitmapRepresentation
from pyrulearn.learners.seco import Pypper
from pyrulearn.models import ConceptCascade

# ---------- fixed settings of the paper ----------
RIPPER_SEED = 111                 # random state of RIPPER (Pypper) and of the warm-start dropout, the same in every run
EXACT_RIPPER_BELOW = 500          # fewer training examples: exactly RIPPER's number of rules per class
FALLBACK_GAP = 2.0                # RIPPER underfits noise-free binary data: training accuracy more than this many
                                  # percentage points below the best possible one ...
FALLBACK_GAP_ANY = 7.5            # ... or at least this many points below it on any binary data
FALLBACK_RULES = 20               # number of rules then: 20,
FALLBACK_RULES_LARGE = 40         # or 40 for data with more than
FALLBACK_LARGE_ABOVE = 65         # 65 binary features (negations not counted)


# ======================================================================================================================
# Data
# ======================================================================================================================

def load_fold(train_csv, test_csv):
    """Training and test data: 0/1 features (the last column is the label) and their negations.
    Column i + d of the returned feature matrices is the negation of column i (d = number of original features)."""
    train, test = pd.read_csv(train_csv), pd.read_csv(test_csv)
    if list(train.columns) != list(test.columns):
        raise ValueError(f"{train_csv} and {test_csv} have different columns")
    X_train, X_test = (with_negations(df.iloc[:, :-1]) for df in (train, test))
    return X_train, train.iloc[:, -1].to_numpy(), X_test, test.iloc[:, -1].to_numpy()


def with_negations(X):
    """The 0/1 features followed by their negations (named <feature>_neg)."""
    X = X.astype(np.int64)
    negated = (1 - X).rename(columns=lambda c: f"{c}_neg")
    return pd.concat([X, negated], axis=1)


def count_consistent_examples(X, y):
    """Largest number of training examples that any classifier can classify correctly: in each group of examples with
    identical features, all examples with the most frequent label of the group."""
    groups = np.ravel(np.unique(np.asarray(X), axis=0, return_inverse=True)[1])
    counts = pd.crosstab(groups, pd.factorize(np.asarray(y))[0]).to_numpy()
    return int(counts.max(axis=1).sum())


def positive_label(y):
    """The label True / 1 of binary data, None for other data."""
    labels = list(np.unique(y))
    truthy = [c for c in labels if bool(c)]
    return truthy[0] if len(labels) == 2 and len(truthy) == 1 else None


# ======================================================================================================================
# Prediction and model size
# ======================================================================================================================

def rule_fires(W, X):
    """fires[k, j] = rule j fires on example k, i.e. none of its conditions is false (W: conditions x rules)."""
    X = np.asarray(X)
    return ((X == 0).astype(np.int32) @ np.rint(np.asarray(W, dtype=float)).astype(np.int32)) == 0


def predict_rule_network(W, X):
    """Binary rule network (basic / advanced / aggregated): positive iff at least one rule fires."""
    return rule_fires(W, X).any(axis=1)


def predict_decision_list(W, rule_class, class_order, X):
    """Decision list: the first class in class_order with a firing rule, the default class (last) if none fires."""
    fires = rule_fires(W, X)
    class_fires = np.column_stack([fires[:, rule_class == c].any(axis=1) for c in class_order[:-1]]) \
        if len(class_order) > 1 else np.zeros((len(fires), 0), dtype=bool)
    first = np.where(class_fires.any(axis=1), class_fires.argmax(axis=1), len(class_order) - 1)
    return np.asarray(class_order)[first]


def used_rules(W):
    """Indices of the distinct rules that are not switched off. A rule is switched off by the pair 'feature 0 and its
    negation' (it can never fire); identical rules count once."""
    W = np.rint(np.asarray(W, dtype=float)).astype(int)   # as integers: Gurobi returns some zeros as -0.0
    half = W.shape[0] // 2
    used, seen = [], set()
    for j in range(W.shape[1]):
        key = W[:, j].tobytes()
        if not (W[0, j] and W[half, j]) and key not in seen:
            seen.add(key)
            used.append(j)
    return used


def print_rules(W, feature_names, rule_class=None, class_order=None):
    """The learned rules, one per line, in decision-list order (feature_names: the original features)."""
    W = np.rint(np.asarray(W, dtype=float))
    half = W.shape[0] // 2
    for j in used_rules(W):
        body = " AND ".join(feature_names[i] if i < half else f"NOT {feature_names[i - half]}"
                            for i in np.flatnonzero(W[:, j])) or "TRUE"
        head = "positive" if rule_class is None else f"class = {rule_class[j]}"
        print(f"    IF {body} THEN {head}")
    if class_order is not None:
        print(f"    ELSE class = {class_order[-1]}")


# ======================================================================================================================
# RIPPER: number of rules per class and warm start
# ======================================================================================================================

def fit_ripper(X, y, class_order=None):
    """RIPPER (pyrulearn's Pypper) on the features including their negations. Default: rules for the rarest class
    first and the most frequent class as default; class_order = [positive, negative] learns rules for the positive
    class of binary data. Returns pyrulearn's ConceptCascade (one concept = the rules of one class)."""
    data = HorizontalBitmapRepresentation(DataSpec([str(c) for c in X.columns]), X.values, np.asarray(y))
    learner = Pypper(k=2, random_state=RIPPER_SEED)
    ripper = learner.fit(data) if class_order is None else learner.fit(data, model=ConceptCascade, order=list(class_order))
    for concept in ripper.concepts:
        print(f"RIPPER, class {concept.label}: {len(concept.rules)} rules")
        for rule in concept.rules:
            print(f"    {rule}")
    print(f"RIPPER default class: {ripper.default_prediction}")
    return ripper


def ripper_rule_matrix(ripper, n_conditions, rules_per_class):
    """RIPPER's decision list as a weight matrix (conditions x rules) with rules_per_class[c] rules per class: a class
    with more RIPPER rules keeps the first ones (learned first, largest coverage), one with fewer is padded with
    switched-off rules (feature 0 and its negation)."""
    blocks = []
    for concept in ripper.concepts:
        n_c = rules_per_class[concept.label]
        rules_c = concept.rules[:n_c]
        block = np.zeros((n_conditions, n_c))
        for j, rule in enumerate(rules_c):
            for literal in rule.conditions:
                block[literal.feature, j] = 1
        block[0, len(rules_c):] = 1
        block[n_conditions // 2, len(rules_c):] = 1
        blocks.append(block)
    return np.hstack(blocks) if blocks else np.zeros((n_conditions, 0))


def rules_per_class(ripper_counts, n_examples, n_features, binary, warm_start, extra_rules_ratio, ripper_fallback,
                    ripper_train_acc, best_train_acc, exact=False):
    """Number of rules per class (Section 5.2), decided on the training data. With r = RIPPER's number of rules of a
    class (a class without RIPPER rules gets none):
      - warm start, exact (--exact_ripper_rules) or fewer than EXACT_RIPPER_BELOW training examples: exactly r;
      - binary data on which RIPPER underfits (ripper_fallback): FALLBACK_RULES, or FALLBACK_RULES_LARGE for more than
        FALLBACK_LARGE_ABOVE binary features (n_features, negations not counted);
      - otherwise r + max(1, ceil(extra_rules_ratio * r))."""
    if warm_start or exact or n_examples < EXACT_RIPPER_BELOW:
        why = ("warm start" if warm_start else "--exact_ripper_rules" if exact
               else f"{n_examples} < {EXACT_RIPPER_BELOW} examples")
        print(f"rules per class = RIPPER's ({why}): {ripper_counts}")
        return dict(ripper_counts)
    if ripper_fallback and binary:
        gap = 100 * (best_train_acc - ripper_train_acc)
        underfits = (gap > FALLBACK_GAP and best_train_acc >= 1.0) or gap >= FALLBACK_GAP_ANY
        print(f"RIPPER training accuracy {ripper_train_acc:.4f}, best possible {best_train_acc:.4f}: gap {gap:.2f} "
              f"percentage points -> {'RIPPER underfits' if underfits else 'rules from RIPPER'}")
        if underfits:
            n_fixed = FALLBACK_RULES_LARGE if n_features > FALLBACK_LARGE_ABOVE else FALLBACK_RULES
            counts = {c: n_fixed for c in ripper_counts}
            print(f"rules per class (fixed, {n_features} binary features): {counts}")
            return counts
    counts = {c: (r + max(1, math.ceil(extra_rules_ratio * r - 1e-9)) if r > 0 else 0) for c, r in ripper_counts.items()}
    print(f"rules per class = RIPPER's + max(1, ceil({extra_rules_ratio:g} * r)): {counts}")
    return counts


def warm_start_dropout_mask(W_ripper, dropout, seed=RIPPER_SEED):
    """Variable reduction (Section 7): True = weight fixed to 0. The weights of RIPPER's rules stay free, and so does a
    random share (1 - dropout) of the weights RIPPER does not use."""
    rng = np.random.default_rng(seed)
    unused = np.argwhere(W_ripper == 0)
    keep = unused[rng.choice(len(unused), size=int((1 - dropout) * len(unused)), replace=False)]
    free = W_ripper.copy()
    for i, j in keep:
        free[i, j] = 1
    return free == 0


# ======================================================================================================================
# MILP models
# ======================================================================================================================

def new_model(name, time_limit, seed, threads):
    model = Model(name)
    model.Params.TimeLimit = time_limit
    model.Params.FeasibilityTol = 1e-9
    model.Params.Threads = threads
    model.Params.Seed = seed          # only changes the search path of Gurobi, not the model
    return model


def solver_info(model):
    if model.SolCount == 0:
        raise RuntimeError(f"no feasible solution within the time limit of {model.Params.TimeLimit:g} s")
    status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time limit"}.get(model.Status, f"status {model.Status}")
    return {"status": status, "objective": model.ObjVal, "bound": model.ObjBound, "mip_gap": model.MIPGap,
            "runtime_s": model.Runtime}


def solve_basic_milp(X, y, n_rules, alpha, time_limit, seed, threads):
    """Basic MILP (Section 4.1) for binary data: y = True for the positive class. X includes the negations.
    Returns the weight matrix W (conditions x rules) and the solver info."""
    X, y = np.asarray(X), np.asarray(y).astype(int)
    n_conditions, n_examples = X.shape[1], X.shape[0]
    half = n_conditions // 2
    model = new_model("basic_milp", time_limit, seed, threads)
    w = model.addVars(n_conditions, n_rules, vtype=GRB.BINARY, name="w")      # condition i is part of rule j
    h = model.addVars(n_examples, n_rules, vtype=GRB.BINARY, name="h")        # rule j fires on example k
    fires = model.addVars(n_examples, vtype=GRB.BINARY, name="fires")         # at least one rule fires on example k
    e = model.addVars(n_examples, vtype=GRB.BINARY, name="e")                 # example k is misclassified
    for i in range(half):
        for j in range(n_rules):
            model.addConstr(w[i, j] + w[i + half, j] <= 1, name=f"not_both_{i}_{j}")
    for k in range(n_examples):
        model.addConstr(e[k] >= fires[k] - y[k])
        model.addConstr(e[k] >= y[k] - fires[k])
        model.addConstr(fires[k] <= quicksum(h[k, j] for j in range(n_rules)), name=f"fires_if_a_rule_fires_{k}")
        for j in range(n_rules):
            model.addConstr(quicksum(w[i, j] * (1 - X[k, i]) for i in range(n_conditions)) >= 1 - h[k, j],
                            name=f"rule_fires_if_complete_{k}_{j}")
            for i in range(n_conditions):
                model.addConstr(w[i, j] * (1 - X[k, i]) <= 1 - h[k, j], name=f"rule_blocked_{k}_{j}_{i}")
            model.addConstr(h[k, j] <= fires[k], name=f"rule_fires_{k}_{j}")
    penalty = alpha * n_examples**0.5 / n_conditions**0.5
    model.setObjective(quicksum(e[k] for k in range(n_examples))
                       + quicksum(w[i, j] for i in range(n_conditions) for j in range(n_rules)) * penalty, GRB.MINIMIZE)
    model.optimize()
    W = np.array([[w[i, j].X for j in range(n_rules)] for i in range(n_conditions)])
    return W, solver_info(model)


def solve_advanced_milp(X, y, n_rules, alpha, time_limit, seed, threads, aggregated):
    """Advanced MILP (Sections 4.2 and 4.3) for binary data: y = True for the positive class. Firing variables h only
    for positive examples; aggregated=False: one constraint per missing condition (h, e continuous),
    aggregated=True: one aggregated constraint per (positive example, rule) (h, e binary).
    The pair (feature 0, its negation) may be used together: that switches a rule off."""
    X, y = np.asarray(X), np.asarray(y)
    n_conditions, n_examples = X.shape[1], X.shape[0]
    half = n_conditions // 2
    missing = {k: [i for i in range(n_conditions) if X[k, i] == 0] for k in range(n_examples)}
    positives = [k for k in range(n_examples) if y[k]]
    negatives = [k for k in range(n_examples) if not y[k]]
    model = new_model("advanced_milp", time_limit, seed, threads)
    w = model.addVars(n_conditions, n_rules, vtype=GRB.BINARY, name="w")
    if aggregated:
        h = model.addVars(positives, range(n_rules), vtype=GRB.BINARY, name="h")
        e = model.addVars(n_examples, vtype=GRB.BINARY, name="e")
    else:
        h = model.addVars(positives, range(n_rules), vtype=GRB.CONTINUOUS, lb=0.0, name="h")
        e = model.addVars(n_examples, vtype=GRB.CONTINUOUS, lb=0.0, name="e")
    for i in range(1, half):
        for j in range(n_rules):
            model.addConstr(w[i, j] + w[i + half, j] <= 1, name=f"not_both_{i}_{j}")
    for k in positives:
        model.addConstr(e[k] >= 1 - quicksum(h[k, j] for j in range(n_rules)), name=f"covered_{k}")
        if aggregated:
            for j in range(n_rules):
                model.addConstr(h[k, j] <= 1 - quicksum(w[i, j] for i in missing[k]) / len(missing[k]))
        else:
            for i in missing[k]:
                for j in range(n_rules):
                    model.addConstr(w[i, j] <= 1 - h[k, j], name=f"rule_blocked_{k}_{i}_{j}")
    for k in negatives:
        for j in range(n_rules):
            model.addConstr(e[k] >= 1 - quicksum(w[i, j] for i in missing[k]), name=f"negative_not_covered_{k}_{j}")
    penalty = alpha * n_examples**0.5 / n_conditions**0.5
    model.setObjective(quicksum(e[k] for k in range(n_examples))
                       + quicksum(w[i, j] for i in range(n_conditions) for j in range(n_rules)) * penalty, GRB.MINIMIZE)
    model.optimize()
    W = np.array([[w[i, j].X for j in range(n_rules)] for i in range(n_conditions)])
    return W, solver_info(model)


def solve_decision_list_milp(X, y, rules_per_class, class_order, alpha, time_limit, seed, threads,
                             complement_pairs, fractional_rows=False, free_switched_off_rules=False,
                             warm_start=None, fixed_to_zero=None):
    """Decision-list MILP (Sections 4.3, 4.4 and 5): binary and multiclass data, aggregated firing constraints.

    rules_per_class: {class: number of rules}; class_order: all classes, the default class (no rules) last. A rule of
        an earlier class wins, so an example of class c is misclassified if no rule of c fires on it or if a rule of an
        earlier class fires on it.
    complement_pairs: write each sum of missing conditions in the shortest of three equivalent forms, using the
        complementary feature pairs (helper variables S, S_neg, D; same optimum and LP bound, fewer nonzeros).
    fractional_rows: the aggregated firing row as h + sum / |missing| <= 1 (the coefficients of the advanced MILP)
        instead of |B| * h + sum <= |B| with integer coefficients.
    free_switched_off_rules: a rule switched off by the pair (feature 0, its negation) costs nothing.
    warm_start: start weights (conditions x rules); fixed_to_zero: boolean mask of weights fixed to 0.
    Returns W (conditions x rules), the class of every rule and the solver info."""
    X, y = np.asarray(X), np.asarray(y)
    n_conditions, n_examples = X.shape[1], X.shape[0]
    half = n_conditions // 2

    # rules: one contiguous block per class, in class order
    rule_class = np.array([c for c in class_order[:-1] for _ in range(rules_per_class[c])])
    n_rules = len(rule_class)
    rank = {c: p for p, c in enumerate(class_order)}
    own_rules = {c: [j for j in range(n_rules) if rule_class[j] == c] for c in class_order}

    # examples with identical features and class always get the same prediction: one row, weighted by their number
    rows = np.column_stack([X.astype(np.int64), [rank[c] for c in y]])
    _, first, counts = np.unique(rows, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)
    X, y, row_weight = X[first[order]], y[first[order]], counts[order]
    n_rows = len(y)
    print(f"decision list: class order {class_order}, rules per class {[len(own_rules[c]) for c in class_order]}, "
          f"{n_rules} rules, {n_examples} examples in {n_rows} distinct rows")

    # which weights are free (all constraints below contain only free weights)
    free = np.ones((n_conditions, n_rules), dtype=bool)
    for c in class_order[:-1]:
        if own_rules[c] and (y == c).any():
            # a condition false on all examples of class c could never let a rule of c fire on its own class
            free[np.ix_(X[y == c].max(axis=0) == 0, own_rules[c])] = False
    free[X.min(axis=0) == 1, :] = False          # a condition true on all examples never blocks a rule
    if fixed_to_zero is not None:
        free &= ~np.asarray(fixed_to_zero, dtype=bool)
    free[[0, half], :] = True                    # the switch-off pair stays free
    print(f"free weights: {int(free.sum())} of {free.size}")

    absent = X == 0                                          # absent[k, i]: condition i is false in row k
    label_rank = np.array([rank[c] for c in y])
    blocks = [(c, np.flatnonzero(y == c), own_rules[c]) for c in class_order[:-1] if own_rules[c] and (y == c).any()]

    model = new_model("decision_list_milp", time_limit, seed, threads)
    # variables, as one vector: w (index i * n_rules + j), then h per class block, then e (then S, S_neg, D)
    n_w = n_conditions * n_rules
    w = model.addMVar(n_w, vtype=GRB.BINARY, lb=0.0, ub=free.reshape(-1).astype(float), name="w")
    h_blocks, offset = [], n_w
    for c, rows_c, rules_c in blocks:                        # h: own rule t fires on row r of its class
        h_c = model.addMVar(len(rows_c) * len(rules_c), vtype=GRB.BINARY, lb=0.0, ub=1.0, name=f"h_{c}")
        h_blocks.append((c, rows_c, rules_c, h_c, offset))
        offset += len(rows_c) * len(rules_c)
    no_rules = [c for c in class_order[:-1] if not own_rules[c]]   # never predicted: their rows are errors
    e_lb = np.isin(y, no_rules).astype(float) if no_rules else 0.0
    e = model.addMVar(n_rows, vtype=GRB.BINARY, lb=e_lb, ub=1.0, name="e")
    e_offset, n_vars = offset, offset + n_rows
    if complement_pairs:
        # S[j] = sum of the free positive weights of rule j, S_neg[j] = of the free negated ones,
        # D[f, j] = w[f_neg, j] - w[f, j]
        pos_free, neg_free = free[:half, :], free[half:, :]
        has_D = pos_free | neg_free
        S = model.addMVar(n_rules, lb=0.0, ub=pos_free.sum(axis=0).astype(float), name="S")
        S_neg = model.addMVar(n_rules, lb=0.0, ub=neg_free.sum(axis=0).astype(float), name="S_neg")
        D = model.addMVar(half * n_rules, lb=-pos_free.reshape(-1).astype(float),
                          ub=neg_free.reshape(-1).astype(float), name="D")
        s_offset, s_neg_offset, d_offset = n_vars, n_vars + n_rules, n_vars + 2 * n_rules
        n_vars = d_offset + half * n_rules
    model.update()

    def w_col(i, j):
        return i * n_rules + j

    def d_col(f, j):
        return d_offset + f * n_rules + j

    def missing_sum(R, j):
        """Terms of the sum of the free weights of rule j whose condition is false in row k, for the rows R:
        directly, or (complement_pairs) as S[j] + sum_{x_kf = 1} D[f, j] or S_neg[j] - sum_{x_kf = 0} D[f, j],
        whichever is shortest (ties: direct). Returns (local row, column, coefficient, number of free missing)."""
        B = absent[R] & free[:, j]
        n_missing = B.sum(axis=1)
        rr, ii = np.nonzero(B)
        if not complement_pairs:
            return rr, w_col(ii, j), np.ones(len(rr)), n_missing
        x_pos = X[R, :half] != 0
        ones, zeros = x_pos & has_D[:, j], ~x_pos & has_D[:, j]
        n_ones, n_zeros = 1 + ones.sum(axis=1), 1 + zeros.sum(axis=1)
        form = np.where((n_missing <= n_ones) & (n_missing <= n_zeros), 0, np.where(n_ones <= n_zeros, 1, 2))
        direct = form[rr] == 0
        r1, r2 = np.flatnonzero(form == 1), np.flatnonzero(form == 2)
        o1, f1 = np.nonzero(ones[r1])
        o2, f2 = np.nonzero(zeros[r2])
        return (np.concatenate([rr[direct], r1, r1[o1], r2, r2[o2]]),
                np.concatenate([w_col(ii[direct], j), np.full(len(r1), s_offset + j), d_col(f1, j),
                                np.full(len(r2), s_neg_offset + j), d_col(f2, j)]),
                np.concatenate([np.ones(int(direct.sum()) + len(r1) + len(o1) + len(r2)), -np.ones(len(o2))]),
                n_missing)

    def add_rows(row_ids, cols, coefs, n, sense, rhs, name):
        if n:
            A = sp.csr_matrix((coefs, (row_ids, cols)), shape=(n, n_vars))
            model.addMConstr(A, None, sense, rhs, name=name)

    # a condition and its negation never in the same rule (except the switch-off pair)
    ii, jj = np.nonzero(free[1:half, :] & free[half + 1:, :])
    ii = ii + 1
    m = len(ii)
    add_rows(np.repeat(np.arange(m), 2), np.column_stack([w_col(ii, jj), w_col(ii + half, jj)]).reshape(-1),
             np.ones(m * 2), m, GRB.LESS_EQUAL, np.ones(m), "not_both")

    # own class: a row is an error unless one of its class's rules fires; a rule fires only if no condition is missing
    for c, rows_c, rules_c, h_c, off in h_blocks:
        n_c, L_c = len(rows_c), len(rules_c)
        h_of_row = off + np.arange(n_c)[:, None] * L_c + np.arange(L_c)[None, :]
        add_rows(np.repeat(np.arange(n_c), L_c + 1), np.column_stack([e_offset + rows_c, h_of_row]).reshape(-1),
                 np.ones(n_c * (L_c + 1)), n_c, GRB.GREATER_EQUAL, np.ones(n_c), f"covered_{c}")
        absent_c = absent[rows_c]
        for t, j in enumerate(rules_c):
            br, bc, bv, nb = missing_sum(rows_c, j)
            keep = np.flatnonzero(nb > 0)                    # a row without free missing condition needs no row
            pos = np.full(n_c, -1)
            pos[keep] = np.arange(len(keep))
            if fractional_rows:
                n_absent = absent_c.sum(axis=1).astype(float)
                term_coefs, h_coefs, rhs = bv / n_absent[br], np.ones(len(keep)), np.ones(len(keep))
            else:
                term_coefs, h_coefs, rhs = bv, nb[keep].astype(float), nb[keep].astype(float)
            add_rows(np.concatenate([pos[br], pos[keep]]), np.concatenate([bc, off + keep * L_c + t]),
                     np.concatenate([term_coefs, h_coefs]), len(keep), GRB.LESS_EQUAL, rhs, f"rule_blocked_{j}")

    # later classes: a row is an error if a rule of an earlier class fires on it
    for j in range(n_rules):
        R = np.flatnonzero(label_rank > rank[rule_class[j]])
        br, bc, bv, _ = missing_sum(R, j)
        add_rows(np.concatenate([np.arange(len(R)), br]), np.concatenate([e_offset + R, bc]),
                 np.concatenate([np.ones(len(R)), bv]), len(R), GRB.GREATER_EQUAL, np.ones(len(R)),
                 f"earlier_rule_blocked_{j}")

    # definitions of the helper variables S, S_neg, D
    if complement_pairs:
        for col0, half_free, base, name in ((s_offset, pos_free, 0, "def_S"), (s_neg_offset, neg_free, half, "def_S_neg")):
            ff, jj = np.nonzero(half_free)
            add_rows(np.concatenate([np.arange(n_rules), jj]), np.concatenate([col0 + np.arange(n_rules), w_col(ff + base, jj)]),
                     np.concatenate([np.ones(n_rules), -np.ones(len(ff))]), n_rules, GRB.EQUAL, np.zeros(n_rules), name)
        ff, jj = np.nonzero(has_D)
        m = len(ff)
        pf, nf = pos_free[ff, jj], neg_free[ff, jj]
        add_rows(np.concatenate([np.arange(m), np.flatnonzero(nf), np.flatnonzero(pf)]),
                 np.concatenate([d_col(ff, jj), w_col(ff[nf] + half, jj[nf]), w_col(ff[pf], jj[pf])]),
                 np.concatenate([np.ones(m), -np.ones(int(nf.sum())), np.ones(int(pf.sum()))]),
                 m, GRB.EQUAL, np.zeros(m), "def_D")

    # warm start: w determines h, e (and S, S_neg, D), so Gurobi gets a complete solution
    if warm_start is not None:
        W0 = np.rint(np.asarray(warm_start, dtype=float))
        fires = (absent.astype(np.int8) @ W0.astype(np.int8)) == 0
        w.Start = W0.reshape(-1)
        for c, rows_c, rules_c, h_c, off in h_blocks:
            h_c.Start = fires[np.ix_(rows_c, rules_c)].astype(float).reshape(-1)
        own_fires = np.zeros(n_rows, dtype=bool)
        earlier_fires = np.zeros(n_rows, dtype=bool)
        for j, c in enumerate(rule_class):
            own_fires |= (y == c) & fires[:, j]
            earlier_fires |= (label_rank > rank[c]) & fires[:, j]
        e.Start = (((y != class_order[-1]) & ~own_fires) | earlier_fires).astype(float)
        if complement_pairs:
            Wf = W0 * free
            S.Start = Wf[:half].sum(axis=0)
            S_neg.Start = Wf[half:].sum(axis=0)
            D.Start = (Wf[half:] - Wf[:half]).reshape(-1)

    # objective: weighted errors + penalty per condition; a switched-off rule may be free (off[j] = 1)
    penalty = alpha * n_examples**0.5 / n_conditions**0.5
    if free_switched_off_rules:
        off = model.addMVar(n_rules, lb=0.0, ub=1.0, name="off")
        for j in range(n_rules):
            model.addConstr(off[j] <= w[w_col(0, j)], name=f"off_pos_{j}")
            model.addConstr(off[j] <= w[w_col(half, j)], name=f"off_neg_{j}")
        model.setObjective(row_weight.astype(float) @ e + penalty * (w.sum() - 2 * off.sum()), GRB.MINIMIZE)
    else:
        model.setObjective(row_weight.astype(float) @ e + penalty * w.sum(), GRB.MINIMIZE)
    model.optimize()
    info = solver_info(model)
    return w.X.reshape(n_conditions, n_rules), rule_class, info


# ======================================================================================================================
# One run
# ======================================================================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training CSV file (0/1 features, label in the last column)")
    parser.add_argument("--test", required=True, help="test CSV file (same columns)")
    parser.add_argument("--model", default="milp", choices=["milp", "basic", "advanced", "aggregated", "sparse"],
                        help="milp = the approach of the comparison tables (default); basic / advanced / aggregated / "
                             "sparse = the formulations compared on the artificial datasets")
    parser.add_argument("--time_limit", type=int, default=300, help="time limit of Gurobi in seconds (default 300)")
    parser.add_argument("--seed", type=int, default=111, help="random seed of Gurobi (default 111)")
    parser.add_argument("--threads", type=int, default=1, help="threads of Gurobi (default 1)")
    parser.add_argument("--alpha", type=float, default=0.06, help="penalty per condition (default 0.06)")
    parser.add_argument("--alpha_noisy", type=float, default=0.2,
                        help="penalty per condition on noisy training data (default 0.2)")
    parser.add_argument("--noise_threshold", type=float, default=0.03,
                        help="training data are noisy if the share of examples that no classifier can classify "
                             "correctly (inconsistency rate) is above this (default 0.03)")
    parser.add_argument("--no_noise_rule", action="store_true",
                        help="alpha on all data, switched-off rules are never free (not used for the paper)")
    parser.add_argument("--n_rules", type=int, default=20,
                        help="basic / advanced / aggregated / sparse: number of rules (default 20)")
    parser.add_argument("--extra_rules_ratio", type=float, default=0.5,
                        help="milp: r + max(1, ceil(ratio * r)) rules for a class with r RIPPER rules (default 0.5)")
    parser.add_argument("--no_ripper_fallback", action="store_true",
                        help="milp: no fixed number of rules when RIPPER underfits binary data")
    parser.add_argument("--exact_ripper_rules", action="store_true",
                        help="milp: exactly RIPPER's number of rules per class also without warm start (no extra rules, "
                             "no fixed number of rules for underfitting RIPPER): the row \"No\" of the warm-start "
                             "experiment")
    parser.add_argument("--warm_start_dropout", type=float, default=None,
                        help="milp: start from RIPPER's rules; this share of the weights RIPPER does not use is fixed to "
                             "0 (variable reduction, e.g. 0.9); default: no warm start")
    parser.add_argument("--result", help="write the results to this JSON file")
    args = parser.parse_args()

    X, y, X_test, y_test = load_fold(args.train, args.test)
    names = list(X.columns[:X.shape[1] // 2])
    n_examples, n_features = X.shape[0], X.shape[1] // 2
    binary = len(np.unique(y)) == 2

    # noisy training data: alpha_noisy instead of alpha, switched-off rules are free
    n_consistent = count_consistent_examples(X, y)
    inconsistency = (n_examples - n_consistent) / n_examples
    noisy = not args.no_noise_rule and inconsistency > args.noise_threshold
    alpha = args.alpha_noisy if noisy else args.alpha
    print(f"{n_examples} training examples, {n_features} binary features, {len(np.unique(y))} classes; "
          f"inconsistency rate {inconsistency:.4f} -> {'noisy' if noisy else 'not noisy'}, alpha {alpha:g}")
    result = {"train": args.train, "test": args.test, "model": args.model, "seed": args.seed,
              "time_limit": args.time_limit, "inconsistency_rate": inconsistency, "noisy": noisy, "alpha": alpha,
              "warm_start_dropout": args.warm_start_dropout}

    positive = positive_label(y)
    if args.model in ("basic", "advanced", "aggregated"):
        if positive is None:
            raise ValueError(f"--model {args.model} needs binary labels with a positive class True / 1")
        y_pos = y == positive
        if args.model == "basic":
            W, info = solve_basic_milp(X, y_pos, args.n_rules, alpha, args.time_limit, args.seed, args.threads)
        else:
            W, info = solve_advanced_milp(X, y_pos, args.n_rules, alpha, args.time_limit, args.seed, args.threads,
                                          aggregated=args.model == "aggregated")
        print("rules:")
        print_rules(W, names)
        train_acc = np.mean(predict_rule_network(W, X) == (y == positive))
        test_acc = np.mean(predict_rule_network(W, X_test) == (y_test == positive))
    else:
        negative = None if positive is None else next(c for c in np.unique(y) if c != positive)
        if args.model == "sparse":
            # the sparse formulation of the comparison: n_rules rules for the positive class, as in the advanced MILP
            if positive is None:
                raise ValueError("--model sparse needs binary labels with a positive class True / 1")
            class_order, budget = [positive, negative], {positive: args.n_rules}
            warm_start = fixed = None
            complement_pairs, fractional = True, True
        else:
            # RIPPER: rules for the positive class on binary data, else for the rarest class first
            ripper = fit_ripper(X, y, None if positive is None else [positive, negative])
            class_order = [c.label for c in ripper.concepts] + [ripper.default_prediction]
            ripper_counts = {c.label: len(c.rules) for c in ripper.concepts}
            W_ripper = ripper_rule_matrix(ripper, X.shape[1], ripper_counts)
            ripper_rule_class = np.array([c for c in class_order[:-1] for _ in range(ripper_counts[c])])
            ripper_train_acc = np.mean(predict_decision_list(W_ripper, ripper_rule_class, class_order, X) == y)
            result["ripper_test_accuracy"] = float(np.mean(
                predict_decision_list(W_ripper, ripper_rule_class, class_order, X_test) == y_test))
            print(f"RIPPER test accuracy: {result['ripper_test_accuracy']:.4f}")
            warm = args.warm_start_dropout is not None
            budget = rules_per_class(ripper_counts, n_examples, n_features, binary, warm, args.extra_rules_ratio,
                                     not args.no_ripper_fallback, ripper_train_acc, n_consistent / n_examples,
                                     exact=args.exact_ripper_rules)
            warm_start = W_ripper if warm else None
            fixed = warm_start_dropout_mask(W_ripper, args.warm_start_dropout) if warm else None
            # complementary feature pairs on binary data, direct sums on multiclass data
            complement_pairs, fractional = binary, False
        W, rule_class, info = solve_decision_list_milp(
            X.values, y, budget, class_order, alpha, args.time_limit, args.seed, args.threads,
            complement_pairs=complement_pairs, fractional_rows=fractional, free_switched_off_rules=noisy,
            warm_start=warm_start, fixed_to_zero=fixed)
        print("rules:")
        print_rules(W, names, rule_class, class_order)
        train_acc = np.mean(predict_decision_list(W, rule_class, class_order, X) == y)
        test_acc = np.mean(predict_decision_list(W, rule_class, class_order, X_test) == y_test)
        result["rules_per_class"] = {str(c): int(n) for c, n in budget.items()}

    used = used_rules(W)
    result |= {"train_accuracy": float(train_acc), "test_accuracy": float(test_acc), "n_rules_used": len(used),
               "n_conditions": int(np.rint(W[:, used]).sum()), **info}
    print(f"training accuracy {train_acc:.4f}, test accuracy {test_acc:.4f}, {len(used)} rules with "
          f"{result['n_conditions']} conditions, {info['status']}, MIP gap {100 * info['mip_gap']:.2f} %")
    if args.result:
        with open(args.result, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
