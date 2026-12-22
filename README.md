# trainforge

[![CI](https://github.com/vishals-3/trainforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals-3/trainforge/actions/workflows/ci.yml)

A distributed-training communication core in dependency-free Python
3.11+ — the layer underneath Horovod / PyTorch DDP / NCCL, built from
scratch: ring all-reduce (scatter-reduce + allgather, actually
executed on buffers, not just modeled), the parameter-server baseline
it replaced, gradient compression with error feedback, synchronous
data-parallel SGD on sharded data, and a straggler/backup-worker
barrier model. Deterministic seeds throughout; no wall clock in the
models (the one timed line in the bench is labeled as such).

## What's inside

- **Ring all-reduce** — chunked scatter-reduce then allgather,
  correct for dimensions that don't divide evenly across ranks.
  Per-rank traffic is ~`2(n-1)/n` vectors regardless of rank count
  (bandwidth-optimal); rounds are `2(n-1)`.
- **Parameter server baseline + alpha-beta model** — root bottleneck
  is `2(n-1)` vectors; the model shows the crossover: parameter
  server wins for tiny tensors (fewer latency rounds), ring wins
  large, and the gap grows with rank count.
- **Gradient compression** — top-k sparsification with error-feedback
  residuals (unsent signal is deferred, never dropped; cumulative
  sent + residual equals cumulative true gradient, tested) and
  per-tensor int8 quantization (error ≤ scale/2, tested). Exact byte
  accounting against the float32 dense baseline.
- **Data-parallel SGD** — disjoint shards, local gradients, averaged
  each step via dense ring or compressed allgather; loss and
  bytes/worker reported per scheme.
- **Stragglers** — lognormal step times at a synchronous barrier;
  backup replicas (speculative execution) trade wasted compute for
  tail-latency cuts, quantified.

## Measured

`python3 bench/bench.py` (alpha=5µs/round, 25 GB/s link, 1M-element
float32 gradient):

| ranks | ring | parameter server |
|------:|-----:|-----------------:|
| 4     | 0.27 ms | 0.97 ms |
| 16    | 0.45 ms | 4.81 ms |
| 64    | 0.95 ms | 20.17 ms |
| 256   | 2.87 ms | 81.61 ms |

Training (4 workers × 64 samples, dim 32, 60 steps, seed 7):
dense final loss 0.0131 at 11,520 bytes/worker sent; top-10% loss
0.0115 at 1,440 bytes sent (8× less; comparable loss on this small
problem, not a claim compression helps); int8 loss 0.0131 at 2,160
bytes sent.

Stragglers (8 workers, 50 steps, lognormal σ=0.6): no backups
makespan 122.4, barrier idle 522.1 worker-units; 2 backups makespan
71.6 (−42%) at 143.3 wasted units; 4 backups 58.8 at 235.1 wasted.

## Run

```sh
python3 -m unittest discover -s tests -v   # 12 tests
python3 bench/bench.py
```

## Honest limits

Single process: ranks are buffers, not machines — no sockets, no
NCCL/GPU, no topology awareness (real systems use hierarchical /
tree / SHARP collectives and overlap communication with backward
compute via gradient bucketing, none of which is modeled here).
Compression byte counts model sparse payloads as allgathered; real
sparse all-reduce is harder. The regression problem is small and
well-conditioned, so compression results show accounting and
convergence sanity, not large-model behavior. See
[ARCHITECTURE.md](ARCHITECTURE.md).
