"""Collective communication: ring all-reduce vs parameter server.

The ring implementation actually performs the scatter-reduce / allgather
schedule on in-process buffers (it is not a formula dressed up as code),
so correctness can be tested element-for-element against a naive sum,
including dimensions that do not divide evenly across ranks.

Communication accounting assumes float32 gradients (4 bytes/element)
unless ``dtype_bytes`` says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CollectiveStats:
    ranks: int
    dim: int
    steps: int                 # communication rounds
    bytes_per_rank: int        # bytes sent by a typical rank
    bottleneck_bytes: int      # bytes sent by the busiest participant
    total_bytes: int           # bytes sent by everyone


def chunk_bounds(dim: int, ranks: int) -> list[tuple[int, int]]:
    """Split ``dim`` into ``ranks`` contiguous chunks, sizes within 1."""
    if dim <= 0 or ranks <= 0:
        raise ValueError("dim and ranks must be positive")
    base, extra = divmod(dim, ranks)
    bounds, start = [], 0
    for r in range(ranks):
        size = base + (1 if r < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def ring_allreduce(vectors, *, average: bool = False,
                   dtype_bytes: int = 4):
    """Sum ``vectors`` (one per rank) via scatter-reduce + allgather.

    Returns ``(result, stats)`` where ``result`` is the reduced vector
    every rank ends up holding.
    """
    ranks = len(vectors)
    if ranks == 0:
        raise ValueError("need at least one rank")
    dim = len(vectors[0])
    if any(len(v) != dim for v in vectors):
        raise ValueError("all ranks must have the same dimension")
    bounds = chunk_bounds(dim, ranks)
    # Per-rank chunk buffers: chunks[rank][chunk] = list[float]
    chunks = [[list(v[a:b]) for a, b in bounds] for v in vectors]
    sent_elems = [0] * ranks

    if ranks > 1:
        # Scatter-reduce: after n-1 steps rank r holds the full sum of
        # chunk (r+1) % n.
        for step in range(ranks - 1):
            incoming = []
            for r in range(ranks):
                send_idx = (r - step) % ranks
                sent_elems[r] += len(chunks[r][send_idx])
                incoming.append(list(chunks[r][send_idx]))
            for r in range(ranks):
                recv_idx = (r - step - 1) % ranks
                src = incoming[(r - 1) % ranks]
                dst = chunks[r][recv_idx]
                for i, x in enumerate(src):
                    dst[i] += x
        # Allgather: circulate the fully-reduced chunks until every
        # rank holds all of them.
        for step in range(ranks - 1):
            incoming = []
            for r in range(ranks):
                send_idx = (r + 1 - step) % ranks
                sent_elems[r] += len(chunks[r][send_idx])
                incoming.append(list(chunks[r][send_idx]))
            for r in range(ranks):
                recv_idx = (r - step) % ranks
                chunks[r][recv_idx] = incoming[(r - 1) % ranks]

    result = [x for chunk in chunks[0] for x in chunk]
    if average:
        result = [x / ranks for x in result]
    per_rank = [s * dtype_bytes for s in sent_elems]
    stats = CollectiveStats(
        ranks=ranks, dim=dim,
        steps=2 * (ranks - 1),
        bytes_per_rank=max(per_rank) if per_rank else 0,
        bottleneck_bytes=max(per_rank) if per_rank else 0,
        total_bytes=sum(per_rank),
    )
    return result, stats


def param_server_stats(ranks: int, dim: int,
                       dtype_bytes: int = 4) -> CollectiveStats:
    """Gather-to-root + broadcast accounting (the pre-ring baseline).

    Workers each send/receive one full vector; the root sends and
    receives ``ranks - 1`` full vectors, which is the bottleneck that
    makes this scale poorly.
    """
    if ranks <= 0 or dim <= 0:
        raise ValueError("ranks and dim must be positive")
    vec = dim * dtype_bytes
    worker = 2 * vec if ranks > 1 else 0
    root = 2 * (ranks - 1) * vec
    return CollectiveStats(
        ranks=ranks, dim=dim,
        steps=2 if ranks > 1 else 0,
        bytes_per_rank=worker,
        bottleneck_bytes=root,
        total_bytes=(ranks - 1) * worker + root,
    )


def alpha_beta_time(stats: CollectiveStats, *, alpha_s: float,
                    bandwidth_bps: float) -> float:
    """Modeled seconds: per-step latency + bottleneck transfer time.

    ``alpha_s`` is per-round latency, ``bandwidth_bps`` is bytes/sec
    of the bottleneck link. This is the standard model used to explain
    why ring wins for large tensors (bandwidth term ~constant in n)
    and loses for tiny ones (2(n-1) latency rounds).
    """
    if bandwidth_bps <= 0:
        raise ValueError("bandwidth must be positive")
    return stats.steps * alpha_s + stats.bottleneck_bytes / bandwidth_bps
