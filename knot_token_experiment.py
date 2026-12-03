"""Reproduce the crossing-token experiment (Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0).

Run: python knot_token_experiment.py
Writes knot_token_predictions.csv and prints the fitted rule and test scores.
The random seeds, sample sizes, feature families, and model settings are fixed.
CSV labels/predictions use 1 for either handedness of trefoil and 0 for unknot.
The pair number is local to each split. Each token lists over/under (O/U),
crossing ID numbered by first appearance, and crossing sign (+/-). Word entries
are signed Artin braid generators. Colors counts all Fox 3-colorings, including
constant ones. The selected count is the feature chosen by the fitted tree.
"""
import csv
import itertools
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


def sign(x):
    return 1 if x > 0 else -1


def rotate(x, n):
    return x[n:] + x[:n]


def generate_braid(rng, crossings, mirror):
    """A marked crossing of a closed two-braid unknots it even after these moves."""
    n = rng.choice((4, 6))
    marked = rng.randrange(3)
    w = [(mirror, i == marked) for i in range(3)]
    # Add n-2 strands by Markov stabilization. These signs force |writhe|=1
    # for both classes and either trefoil handedness.
    signs = [mirror] * ((n - 4) // 2) + [-mirror] * (n // 2)
    rng.shuffle(signs)
    added_pairs = (crossings - (3 + n - 2)) // 2
    pair_stages = [rng.randrange(2, n + 1) for _ in range(added_pairs)]
    for strands in range(2, n + 1):
        for _ in range(pair_stages.count(strands)):
            gen = rng.randint(1, strands - 1) * rng.choice((-1, 1))
            pos = rng.randrange(len(w) + 1)
            w[pos:pos] = [(gen, False), (-gen, False)]
            w = rotate(w, rng.randrange(len(w)))
        if strands < n:
            w = rotate(w, rng.randrange(len(w)))
            w.append((strands * signs[strands - 2], False))
    # Commute disjoint crossings, or use the three-crossing braid relation.
    # Protect the marked crossing from three-crossing relations so switching
    # that single crossing commutes with every applied move in the pair.
    for _ in range(10 * crossings):
        pos = rng.randrange(len(w) - 1)
        x, y = w[pos:pos + 2]
        if abs(abs(x[0]) - abs(y[0])) > 1:
            w[pos], w[pos + 1] = y, x
        elif pos + 2 < len(w):
            z = w[pos + 2]
            if (not any((x[1], y[1], z[1])) and x[0] == z[0] and
                    sign(x[0]) == sign(y[0]) and abs(x[0] - y[0]) == 1):
                w[pos:pos + 3] = [y, x, y]
    assert len(w) == crossings and sum(flag for _, flag in w) == 1
    return n, w


def gauss_visits(strands, word):
    """Trace a closed braid downward; tokens are (crossing id, over, handedness)."""
    at = list(range(strands))
    visits = [[] for _ in at]
    for crossing, gen in enumerate(word):
        i = abs(gen) - 1
        left, right = at[i:i + 2]
        visits[left].append((crossing, gen > 0, sign(gen)))
        visits[right].append((crossing, gen < 0, sign(gen)))
        at[i:i + 2] = right, left
    bottom = {strand: slot for slot, strand in enumerate(at)}
    result, used = [], set()
    strand = 0
    while strand not in used:
        used.add(strand)
        result.extend(visits[strand])
        strand = bottom[strand]
    assert len(used) == strands and len(result) == 2 * len(word)
    return result


def canonical_shadow(visits):
    """Forget crossings' signs/depth; quotient by relabeling, start and traversal."""
    ids = [v[0] for v in visits]
    options = []
    for order in (ids, ids[::-1]):
        for i in range(len(order)):
            relabel = {}
            options.append(bytes(relabel.setdefault(x, len(relabel))
                                 for x in rotate(order, i)))
    return min(options)


def fox_dimension(visits):
    """Nullity over F_3 for 2*over - under_in - under_out = 0."""
    n = len(visits) // 2
    matrix = np.zeros((n, n), dtype=int)
    arc = 0
    for crossing, over, _ in visits:
        if over:
            matrix[crossing, arc] += 2
        else:
            matrix[crossing, arc] -= 1
            arc = (arc + 1) % n
            matrix[crossing, arc] -= 1
    assert arc == 0
    matrix %= 3
    rank = 0
    for col in range(n):
        nonzero = np.flatnonzero(matrix[rank:, col])
        if len(nonzero) == 0:
            continue
        row = rank + int(nonzero[0])
        matrix[[rank, row]] = matrix[[row, rank]]
        pivot = matrix[rank] * matrix[rank, col] % 3
        lower = matrix[rank + 1:]
        lower[:] = (lower - lower[:, col, None] * pivot) % 3
        rank += 1
    return n - rank


def local_features(visits):
    """Counts of cyclic words of 1-3 visits, with over/under and handedness."""
    words = [('O' if over else 'U') + ('+' if s > 0 else '-')
             for _, over, s in visits]
    circ = words + words[:2]
    counts = {}
    for i in range(len(words)):
        for k in (1, 2, 3):
            word = ''.join(circ[i:i + k])
            counts[word] = counts.get(word, 0) + 1
    return counts


FEATURES = list(itertools.product(('AABB', 'ABAB', 'ABBA'), 'OU', 'OU'))


def pair_features(visits):
    """All 12 signed counts of possible two-crossing traversal patterns."""
    seen = {}
    for i, (crossing, over, weight) in enumerate(visits):
        if crossing in seen:
            seen[crossing].append(i)
        else:
            seen[crossing] = [i, 'O' if over else 'U', weight]
    counts = dict.fromkeys(FEATURES, 0)
    for a, b in itertools.combinations(seen.values(), 2):
        shape = 'AABB' if a[3] < b[0] else ('ABAB' if a[3] < b[3] else 'ABBA')
        counts[shape, a[1], b[1]] += a[2] * b[2]
    return [counts[f] for f in FEATURES]


def relabeled_text(visits):
    labels = {}
    out = []
    for crossing, over, weight in visits:
        label = labels.setdefault(crossing, len(labels) + 1)
        out.append(f"{'O' if over else 'U'}{label}{'+' if weight > 0 else '-'}")
    return ' '.join(out)


def sequence_input(text):
    """Raw visit IDs and two flags; wrap at the end so all slots see training data."""
    symbols = text.split()
    crossings = len(symbols) // 2
    # 64 slots span the full traversal of every diagram in this experiment.
    assert len(symbols) <= 64
    fields = [(int(token[1:-1]) / crossings, 1 if token[0] == 'O' else -1,
               1 if token[-1] == '+' else -1) for token in symbols]
    values = [value for visit in itertools.islice(itertools.cycle(fields), 64)
              for value in visit]
    return values + [crossings / 32]


def dataset(name, num_pairs, lengths, seed, shadows):
    rng = random.Random(seed)
    rows = []
    while len(rows) < 2 * num_pairs:
        pair = len(rows) // 2
        mirror = (-1, 1)[pair % 2]
        nc = rng.choice(lengths)
        n, w = generate_braid(rng, nc, mirror)
        trefoil_word = [g for g, _ in w]
        unknot_word = [-g if flag else g for g, flag in w]
        trefoil, unknot = [gauss_visits(n, word) for word in (trefoil_word, unknot_word)]
        key = canonical_shadow(trefoil)
        if key in shadows:
            continue
        shadows.add(key)
        assert [v[0] for v in trefoil] == [v[0] for v in unknot]
        modified = {a[0] for a, b in zip(trefoil, unknot) if a != b}
        assert len(modified) == 1
        assert abs(sum(sign(g) for g in trefoil_word)) == abs(sum(sign(g) for g in unknot_word)) == 1
        offset = rng.randrange(2 * nc)
        reverse = rng.choice((True, False))
        for label, word, v in [(1, trefoil_word, trefoil), (0, unknot_word, unknot)]:
            v = rotate(v[::-1] if reverse else v, offset)
            dimension = fox_dimension(v)
            assert dimension == 1 + label, (name, pair, word, dimension, label)
            rows.append(dict(split=name, pair=pair, label=label, crossings=nc,
                             strands=n, writhe=sum(map(sign, word)), word=word,
                             tokens=relabeled_text(v), colors=3**dimension,
                             local=local_features(v), features=pair_features(v)))
    return rows


def main():
    shadow_registry = set()
    train = dataset('training', 1000, [9, 11, 13, 15, 17], 17021, shadow_registry)
    short = dataset('held-out', 250, [9, 11, 13, 15, 17], 72114, shadow_registry)
    long = dataset('longer', 500, [23, 25, 27, 29, 31], 9823, shadow_registry)
    assert len(shadow_registry) == 1750
    labels = [r['label'] for r in train]
    vector = DictVectorizer()
    local = LogisticRegression(C=1.0, max_iter=2000)
    local.fit(vector.fit_transform([r['local'] for r in train]), labels)
    neural = MLPClassifier(hidden_layer_sizes=(96, 32), batch_size=64,
                           random_state=np.random.RandomState(485), alpha=0.01)
    x_train = np.array([sequence_input(r['tokens']) for r in train], dtype=np.float32)
    for _ in range(60):
        neural.partial_fit(x_train, labels, classes=[0, 1])
    tree = DecisionTreeClassifier(max_depth=1, random_state=172)
    tree.fit([r['features'] for r in train], labels)
    feature = tree.tree_.feature[0]
    threshold = tree.tree_.threshold[0]
    print('Decision stump:', FEATURES[feature], 'threshold', threshold,
          'predictions below/above:', np.argmax(tree.tree_.value[1:, 0, :], axis=1))
    rows = train + short + long
    for chunk in (train, short, long):
        y = np.array([r['label'] for r in chunk])
        p_local = local.predict(vector.transform([r['local'] for r in chunk]))
        x = np.array([sequence_input(r['tokens']) for r in chunk], dtype=np.float32)
        p_neural = neural.predict(x)
        p_pair = tree.predict([r['features'] for r in chunk])
        for name, pred in [('local', p_local), ('neural', p_neural), ('pair', p_pair)]:
            correct = (pred == y)
            print(chunk[0]['split'], name, 'diagrams', sum(correct), '/', len(y),
                  'both in pair', sum(correct.reshape(-1, 2).all(axis=1)), '/', len(y)//2)
        for r, p1, pn, p2 in zip(chunk, p_local, p_neural, p_pair):
            r.update(local_prediction=int(p1), neural_prediction=int(pn),
                     pair_prediction=int(p2), selected_count=r['features'][feature])
    fields = ['split','pair','label','crossings','strands','writhe','word','tokens','colors',
              'selected_count','local_prediction','neural_prediction','pair_prediction']
    with Path('knot_token_predictions.csv').open('w', newline='') as f:
        csv_out = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        csv_out.writeheader()
        csv_out.writerows(rows)
    # The original radial trefoil has three equal crossing signs. Simultaneously
    # reversing all signs gives the same pair counts for this traversal.
    radial = [(0,1,1),(1,0,1),(2,1,1),(0,0,1),(1,1,1),(2,0,1)]
    for handedness in (-1, 1):
        for crossing in (None, 0, 1, 2):
            v = [(c, not over, -handedness) if c == crossing else (c, over, handedness)
                 for c, over, _ in radial]
            feat = pair_features(v)
            direct = np.array([sequence_input(relabeled_text(v))], dtype=np.float32)
            print('Radial trefoil, uniform sign', handedness, 'switched crossing',
                  crossing, 'pair prediction', tree.predict([feat])[0],
                  'sequence prediction', neural.predict(direct)[0],
                  'Fox colorings', 3**fox_dimension(v))
    cinq = gauss_visits(2, [1]*5)
    print('Out-of-class cinquefoil:', 'pair count', pair_features(cinq)[feature],
          'model label', tree.predict([pair_features(cinq)])[0])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
