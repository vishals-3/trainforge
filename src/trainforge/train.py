"""Data-parallel SGD on sharded synthetic regression + straggler model.

Each worker owns a disjoint data shard, computes a local gradient,
and gradients are averaged across workers each step (synchronous
data parallelism). Communication is accounted per worker per step:
dense via ring all-reduce bytes, compressed via payload bytes
(sparse payloads are allgathered, so a worker receives every other
worker's payload -- ``bytes_received`` reflects that).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .collective import ring_allreduce
from .compress import Int8Quantizer, TopKCompressor


def make_dataset(samples: int, dim: int, *, seed: int = 7,
                 noise: float = 0.1):
    """Return (X, y, true_weights) for y = X.w + noise."""
    rng = random.Random(seed)
    w = [rng.gauss(0, 1) for _ in range(dim)]
    X = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(samples)]
    y = [sum(xj * wj for xj, wj in zip(x, w)) + rng.gauss(0, noise)
         for x in X]
    return X, y, w


def _local_grad(weights, X, y):
    dim = len(weights)
    grad = [0.0] * dim
    for x, yi in zip(X, y):
        err = sum(xj * wj for xj, wj in zip(x, weights)) - yi
        for j in range(dim):
            grad[j] += 2.0 * err * x[j]
    return [g / len(X) for g in grad]


def _loss(weights, X, y):
    return sum((sum(xj * wj for xj, wj in zip(x, weights)) - yi) ** 2
               for x, yi in zip(X, y)) / len(X)


@dataclass
class TrainResult:
    weights: list
    losses: list = field(default_factory=list)
    bytes_sent_per_worker: int = 0
    bytes_received_per_worker: int = 0


def train(*, workers: int = 4, dim: int = 32, samples_per_worker: int = 64,
          steps: int = 60, lr: float = 0.05, seed: int = 7,
          scheme: str = "dense", topk_ratio: float = 0.1) -> TrainResult:
    """Synchronous data-parallel SGD.

    ``scheme`` is ``dense`` (ring all-reduce), ``topk`` (top-k +
    error feedback) or ``int8``.
    """
    if scheme not in ("dense", "topk", "int8"):
        raise ValueError(f"unknown scheme {scheme!r}")
    X, y, _ = make_dataset(workers * samples_per_worker, dim, seed=seed)
    shards = [(X[i * samples_per_worker:(i + 1) * samples_per_worker],
               y[i * samples_per_worker:(i + 1) * samples_per_worker])
              for i in range(workers)]
    weights = [0.0] * dim
    compressors = [TopKCompressor(dim, max(1, round(dim * topk_ratio)))
                   for _ in range(workers)]
    result = TrainResult(weights=weights)

    for _ in range(steps):
        grads = [_local_grad(weights, sx, sy) for sx, sy in shards]
        if scheme == "dense":
            mean_grad, stats = ring_allreduce(grads, average=True)
            result.bytes_sent_per_worker += stats.bytes_per_rank
            result.bytes_received_per_worker += stats.bytes_per_rank
        else:
            dense_parts, payload = [], 0
            for w_id, g in enumerate(grads):
                if scheme == "topk":
                    idx, vals, payload = compressors[w_id].compress(g)
                    dense_parts.append(
                        TopKCompressor.decompress(dim, idx, vals))
                else:
                    codes, scale, payload = Int8Quantizer.compress(g)
                    dense_parts.append(
                        Int8Quantizer.decompress(codes, scale))
            mean_grad = [sum(p[j] for p in dense_parts) / workers
                         for j in range(dim)]
            # Sparse/quantized payloads are allgathered: send one,
            # receive everyone else's.
            result.bytes_sent_per_worker += payload
            result.bytes_received_per_worker += payload * (workers - 1)
        weights = [w - lr * g for w, g in zip(weights, mean_grad)]
        result.losses.append(_loss(weights, X, y))
    result.weights = weights
    return result


@dataclass
class StragglerStats:
    makespan: float
    idle_time: float        # summed worker-seconds spent at the barrier
    wasted_time: float      # backup work discarded


def simulate_stragglers(*, workers: int = 8, steps: int = 50,
                        seed: int = 7, mu: float = 0.0,
                        sigma: float = 0.6,
                        backups: int = 0) -> StragglerStats:
    """Synchronous-barrier step times with optional backup workers.

    Step times are lognormal (median e^mu). With ``backups`` extra
    replicas launched per step, the step ends when the fastest
    ``workers`` replicas finish; the rest are discarded. This is the
    classic backup-task / speculative-execution trade: extra compute
    to cut tail latency at the barrier.
    """
    if workers <= 0 or steps <= 0 or backups < 0:
        raise ValueError("workers/steps positive, backups >= 0")
    rng = random.Random(seed)
    makespan = idle = wasted = 0.0
    for _ in range(steps):
        times = sorted(rng.lognormvariate(mu, sigma)
                       for _ in range(workers + backups))
        chosen, discarded = times[:workers], times[workers:]
        step_time = chosen[-1]
        makespan += step_time
        idle += sum(step_time - t for t in chosen)
        wasted += sum(min(t, step_time) for t in discarded)
    return StragglerStats(makespan, idle, wasted)
