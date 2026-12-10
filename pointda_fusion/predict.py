"""Fit on two PointDA-10 source domains and predict the held-out domain."""
import argparse
from pathlib import Path

import numpy as np

from correction import evaluate_margin, proposals, residual_inputs, select_strength
from features import choose_pairs, norm, probability, read, ridge, standard, support

DOMAINS = ("modelnet", "scannet", "shapenet")


def rank_views(sources, target, point_probs):
    labels = np.concatenate([s["y"] for s in sources])
    domains = np.repeat([0, 1], [len(s["y"]) for s in sources])
    features = np.vstack([np.hstack([s["cls"], s["fg"]]) for s in sources])
    views = target["views"]
    width = views.shape[-1]

    def fit(groups, penalty):
        weights, intercept = ridge(features, labels, groups, penalty)
        return weights[:width].astype(float), (target["fg"] @ weights[width:] + intercept).astype(float)

    main, bias = fit(np.zeros_like(labels), 1.)
    balanced, balanced_bias = fit(10 * domains + labels, 10.)
    scores = views @ main + bias[:, None, :]
    attention = np.exp((scores - scores.max(1, keepdims=True)) / .15)

    def classify(weights, residual=0.):
        pooled = norm(np.einsum("ij,ijk->ik", target["area"] * weights, views))
        per_class = attention * weights[:, :, None]
        local = (per_class * scores).sum(1) / per_class.sum(1)
        z = pooled @ main + bias + residual
        return (standard(z) + standard(z + local + residual)
                + standard(pooled @ balanced + balanced_bias + residual)) / 3

    initial = classify(np.ones_like(target["area"]))
    centers = []
    for s in sources:
        means = np.stack([s["cls"][s["y"] == k].mean(0, dtype=float) for k in range(10)])
        centers.append(means - means.mean(0))

    def similarity(prior, bank):
        return np.einsum("bij,bj->bi", views, norm(prior @ bank))

    visual = np.minimum(*[similarity(probability(initial), c) for c in centers])
    alignment = (visual + similarity(point_probs, sum(centers))) / .06
    weights = np.exp(alignment - alignment.max(1, keepdims=True))
    return initial.argsort(1)[:, -2:], weights, classify


def supported_choice(sources, target, logits):
    fields = {k: np.stack([support(s[k], s["y"], target[k]) for s in sources])
              for k in ("cls", "fg", "contrast", "geo")}
    appearance = sum(fields[k][:, 0] for k in ("cls", "fg", "contrast")) / 3
    supported = ((appearance.max(0) >= .015) | (fields["geo"][:, 0].max(0) >= .03)
                 | (fields["cls"][:, 1].min(0) >= .05))
    distinct = fields["contrast"][:, 1].min(0) >= .25
    order = logits.argsort(1)[:, ::-1]
    rows = np.arange(len(order))
    keep = np.where(supported[rows, order[:, 0], None], distinct, supported)
    # An empty mask preserves the highest-ranked class.
    return order[rows, np.take_along_axis(keep, order, axis=1).argmax(1)]


def refine_pairs(sources, target, top_two, prediction):
    result = prediction.copy()
    reference = max(sources, key=lambda s: len(s["y"]))
    for i, j in choose_pairs(sources):
        rows = (top_two.min(1) == i) & (top_two.max(1) == j) & np.isin(prediction, [i, j])
        if not rows.any():
            continue
        pair = [i, j]
        pooled = np.vstack([s["cls"][np.isin(s["y"], pair)] for s in sources])
        origin = pooled.astype(float).mean(0)
        means = np.array([[s["cls"][s["y"] == k].mean(0, dtype=float) for k in pair] for s in sources])
        shift = (means[1] - means[0]).mean(0)
        axis = norm(shift)
        separation = np.linalg.norm((means[:, 1] - means[:, 0]).mean(0))
        strength = min(1., np.linalg.norm(shift) / max(separation, 1e-8))

        def transform(x):
            centered = x.astype(float) - origin
            return norm(centered + strength * (centered @ axis)[:, None] * axis)

        a, b = [transform(reference["cls"][reference["y"] == k]).mean(0) for k in pair]
        margin = transform(target["cls"][rows]) @ (b - a) + (a @ a - b @ b) / 2
        result[rows] = np.where(margin > 0, j, i)
    return result


def predict(data, point_root, domain):
    sources = [read(data, k, True) for k in DOMAINS if k != domain]
    target = read(data, domain, False)
    with np.load(point_root / domain / "target/e26.npz") as point:
        ids = point["indices"].ravel()
        order = ids.argsort()
        rank = np.searchsorted(ids[order], target["ids"])
        if (np.unique(ids).size != len(ids) or np.any(rank >= len(ids))
                or not np.array_equal(ids[order[rank]], target["ids"])):
            raise ValueError(f"Point predictions do not cover unique target IDs for {domain}")
        prior = probability(point["logits"][order[rank]].astype(float))
    top_two, weights, classify = rank_views(sources, target, prior)
    (visual, query_v, geo, query_g), error, _, _ = residual_inputs(sources, target, 829)
    strength, _ = select_strength(sources)
    delta = evaluate_margin(visual * geo, query_v * query_g, error) * strength["paired"]
    choice = supported_choice(sources, target, classify(weights, delta))
    local = refine_pairs(sources, target, top_two, choice)
    retrieval = proposals(sources, target)["paired"]
    return target["ids"], np.where(retrieval >= 0, retrieval, local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--point-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=(*DOMAINS, "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS if args.target == "all" else [args.target]:
        ids, predictions = predict(args.data, args.point_root, domain)
        np.savez_compressed(args.output / f"{domain}.npz", ids=ids, prediction=predictions)
        print(f"{domain}: wrote {len(ids)} predictions", flush=True)
