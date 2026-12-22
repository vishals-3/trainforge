"""Measured bench: modeled collective time, real training bytes/loss,
straggler tail. Run: python3 bench/bench.py [dim]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trainforge import (alpha_beta_time, param_server_stats,
                        ring_allreduce, simulate_stragglers, train)


def main():
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    alpha, bw = 5e-6, 25e9  # 5us/round, 25 GB/s link
    print(f"alpha-beta model, dim={dim} float32, alpha=5us, bw=25GB/s")
    from trainforge.collective import CollectiveStats
    for ranks in (4, 16, 64, 256):
        # Stats at full dim without materializing the vectors.
        vec = dim * 4
        ring = CollectiveStats(ranks, dim, 2 * (ranks - 1),
                               int(2 * (ranks - 1) / ranks * vec),
                               int(2 * (ranks - 1) / ranks * vec), 0)
        ps = param_server_stats(ranks, dim)
        print(f"  ranks={ranks:4d} ring "
              f"{alpha_beta_time(ring, alpha_s=alpha, bandwidth_bps=bw)*1e3:8.2f}ms"
              f"  param-server "
              f"{alpha_beta_time(ps, alpha_s=alpha, bandwidth_bps=bw)*1e3:8.2f}ms")

    vecs = [[float(i)] * 20_000 for i in range(8)]
    t0 = time.perf_counter()
    ring_allreduce(vecs)
    print(f"ring schedule executed in-process: dim=20000 ranks=8 "
          f"in {(time.perf_counter()-t0)*1e3:.1f}ms")

    for scheme in ("dense", "topk", "int8"):
        res = train(scheme=scheme)
        print(f"train {scheme:6s} final loss {res.losses[-1]:.4f} "
              f"bytes/worker sent {res.bytes_sent_per_worker} "
              f"received {res.bytes_received_per_worker}")

    for backups in (0, 1, 2, 4):
        s = simulate_stragglers(workers=8, steps=50, backups=backups)
        print(f"stragglers backups={backups} makespan {s.makespan:.1f} "
              f"idle {s.idle_time:.1f} wasted {s.wasted_time:.1f}")


if __name__ == "__main__":
    main()
