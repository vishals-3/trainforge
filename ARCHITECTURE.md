# Architecture

## Why ring all-reduce

A parameter server makes one root receive and send `n-1` full
gradient vectors: its link is the bottleneck and total time grows
linearly in rank count for a fixed model size. Ring all-reduce
splits the vector into `n` chunks. In scatter-reduce, each rank
repeatedly sends one chunk to its successor and adds the chunk it
receives into its own buffer; after `n-1` rounds every rank holds
the fully reduced version of exactly one chunk. Allgather then
circulates those chunks for another `n-1` rounds. Each rank sends
about `2(n-1)/n` vectors total — approaching 2 vectors as `n`
grows, independent of `n` — at the cost of `2(n-1)` latency rounds.
The alpha-beta model (`steps * alpha + bottleneck_bytes / bw`)
captures both terms and the resulting crossover: latency-bound
small tensors prefer fewer rounds, bandwidth-bound large tensors
prefer the ring. Production libraries (NCCL, Horovod) pick among
ring/tree/hierarchical algorithms by size and topology for exactly
this reason.

Uneven dimensions: chunk sizes differ by at most one element
(`chunk_bounds`), and the schedule is index arithmetic modulo `n`,
so correctness does not depend on divisibility — the tests check
element-for-element equality with a naive sum across rank counts
1–8 and dims including primes.

## Compression and error feedback

Top-k without memory is biased: small coordinates may never be
sent, and training can stall away from the optimum. Error feedback
keeps the unsent remainder in a per-worker residual added to the
next gradient, turning dropping into deferring. The invariant the
tests assert: cumulative sent + residual = cumulative true
gradient, with the residual bounded. Int8 quantization here is
stateless per-tensor symmetric scaling; its error bound is half a
quantization step. In the training loop, compressed payloads are
allgathered (each worker reconstructs the mean from everyone's
payload), so received bytes grow with worker count even as sent
bytes shrink — the accounting shows both, which is the honest
trade against dense ring traffic that is symmetric.

## Stragglers

Synchronous training makes every step as slow as the slowest
worker, so step time is a max of lognormals and barrier idle time
dominates as workers are added. Backup replicas launch redundant
copies and take the fastest `n` finishers: makespan falls sharply
while wasted compute rises. The simulator reports both sides so
the trade is a decision, not a slogan. Real systems also use
partial synchronization / bounded staleness, which changes the
optimization semantics and is deliberately out of scope here.

## Layout

- `src/trainforge/collective.py` — ring schedule, parameter-server
  accounting, alpha-beta model
- `src/trainforge/compress.py` — top-k + error feedback, int8
- `src/trainforge/train.py` — sharded data-parallel SGD, straggler
  simulation
- `tests/test_trainforge.py` — correctness vs naive sum, byte
  formulas, crossover, conservation invariant, convergence
- `bench/bench.py` — modeled collective times, training
  bytes/loss, straggler table
