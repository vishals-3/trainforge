import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trainforge import (Int8Quantizer, TopKCompressor, alpha_beta_time,
                        chunk_bounds, make_dataset, param_server_stats,
                        ring_allreduce, simulate_stragglers, train)


class TestRing(unittest.TestCase):
    def test_matches_naive_sum_many_shapes(self):
        rng = random.Random(1)
        for ranks in (1, 2, 3, 4, 5, 8):
            for dim in (1, 3, 10, 31, 100):
                vecs = [[rng.uniform(-1, 1) for _ in range(dim)]
                        for _ in range(ranks)]
                result, _ = ring_allreduce(vecs)
                expected = [sum(v[j] for v in vecs) for j in range(dim)]
                for a, b in zip(result, expected):
                    self.assertAlmostEqual(a, b, places=9)

    def test_average(self):
        result, _ = ring_allreduce([[1.0, 2.0], [3.0, 4.0]],
                                   average=True)
        self.assertEqual(result, [2.0, 3.0])

    def test_chunk_bounds_cover_and_balance(self):
        bounds = chunk_bounds(100, 6)
        sizes = [b - a for a, b in bounds]
        self.assertEqual(sum(sizes), 100)
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_ring_bytes_near_bandwidth_optimal(self):
        # Per-rank sent bytes ~= 2*(n-1)/n * vector bytes, and does
        # not grow with n the way the parameter-server root does.
        dim = 10_000
        for ranks in (4, 8, 16, 64):
            _, stats = ring_allreduce([[0.0] * dim] * ranks)
            ideal = 2 * (ranks - 1) / ranks * dim * 4
            self.assertAlmostEqual(stats.bytes_per_rank, ideal,
                                   delta=dim * 4 / ranks)
            self.assertEqual(stats.steps, 2 * (ranks - 1))

    def test_param_server_root_is_bottleneck(self):
        stats = param_server_stats(16, 10_000)
        self.assertEqual(stats.bottleneck_bytes, 2 * 15 * 10_000 * 4)
        self.assertGreater(stats.bottleneck_bytes,
                           5 * stats.bytes_per_rank)

    def test_alpha_beta_crossover(self):
        # Tiny tensor: parameter server wins (fewer latency rounds).
        # Large tensor: ring wins (bandwidth-optimal).
        alpha, bw = 5e-6, 25e9
        small_ring = alpha_beta_time(
            ring_allreduce([[0.0] * 64] * 16)[1],
            alpha_s=alpha, bandwidth_bps=bw)
        small_ps = alpha_beta_time(param_server_stats(16, 64),
                                   alpha_s=alpha, bandwidth_bps=bw)
        self.assertLess(small_ps, small_ring)
        # Stats-only at this size: materializing 16 x 10M Python floats
        # would be gigabytes. Ring bottleneck ~= 2*(n-1)/n * vec bytes.
        from trainforge.collective import CollectiveStats
        vec = 10_000_000 * 4
        ring_stats = CollectiveStats(
            16, 10_000_000, 30, int(2 * 15 / 16 * vec),
            int(2 * 15 / 16 * vec), 0)
        big_ring = alpha_beta_time(ring_stats, alpha_s=alpha,
                                   bandwidth_bps=bw)
        big_ps = alpha_beta_time(param_server_stats(16, 10_000_000),
                                 alpha_s=alpha, bandwidth_bps=bw)
        self.assertLess(big_ring, big_ps)


class TestCompression(unittest.TestCase):
    def test_topk_error_feedback_conserves_signal(self):
        # Over many rounds of a constant gradient, cumulative sent +
        # residual must equal cumulative true gradient: nothing is
        # permanently dropped, only deferred.
        dim, k, rounds = 20, 2, 50
        comp = TopKCompressor(dim, k)
        grad = [1.0 / (i + 1) for i in range(dim)]
        sent_total = [0.0] * dim
        for _ in range(rounds):
            idx, vals, payload = comp.compress(grad)
            self.assertEqual(payload, k * 8)
            dense = TopKCompressor.decompress(dim, idx, vals)
            sent_total = [s + d for s, d in zip(sent_total, dense)]
        for j in range(dim):
            self.assertAlmostEqual(sent_total[j] + comp.residual[j],
                                   rounds * grad[j], places=9)
        # And the residual stays bounded (deferred, not accumulating).
        self.assertLess(max(abs(r) for r in comp.residual), 2.0)

    def test_int8_error_bound(self):
        rng = random.Random(3)
        grad = [rng.gauss(0, 1) for _ in range(500)]
        codes, scale, payload = Int8Quantizer.compress(grad)
        approx = Int8Quantizer.decompress(codes, scale)
        self.assertEqual(payload, 500 + 4)
        for g, a in zip(grad, approx):
            self.assertLessEqual(abs(g - a), scale / 2 + 1e-12)


class TestTraining(unittest.TestCase):
    def test_dense_training_recovers_weights(self):
        _, _, true_w = make_dataset(256, 32, seed=7)
        result = train(scheme="dense")
        self.assertLess(result.losses[-1], result.losses[0] * 0.05)
        err = math.sqrt(sum((a - b) ** 2 for a, b in
                            zip(result.weights, true_w)) / len(true_w))
        self.assertLess(err, 0.2)

    def test_compressed_training_still_converges_cheaper(self):
        dense = train(scheme="dense")
        topk = train(scheme="topk", topk_ratio=0.1)
        int8 = train(scheme="int8")
        for res in (topk, int8):
            self.assertLess(res.losses[-1], res.losses[0] * 0.2)
            self.assertLess(res.bytes_sent_per_worker,
                            dense.bytes_sent_per_worker)

    def test_straggler_backups_cut_makespan(self):
        base = simulate_stragglers(workers=8, steps=50, backups=0)
        backed = simulate_stragglers(workers=8, steps=50, backups=2)
        self.assertLess(backed.makespan, base.makespan)
        self.assertGreater(backed.wasted_time, 0)
        # Deterministic for a fixed seed.
        again = simulate_stragglers(workers=8, steps=50, backups=2)
        self.assertEqual(backed, again)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ring_allreduce([])
        with self.assertRaises(ValueError):
            ring_allreduce([[1.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            TopKCompressor(4, 5)
        with self.assertRaises(ValueError):
            train(scheme="nope")


if __name__ == "__main__":
    unittest.main()
