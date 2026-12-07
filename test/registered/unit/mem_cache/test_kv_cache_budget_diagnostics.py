"""Reject exhausted KV/state budgets before publishing hybrid slot counts."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKVCacheBudgetDiagnostics(unittest.TestCase):
    def setUp(self):
        self.schedule = SimpleNamespace(
            mem_fraction_static=0.85,
            prefill_max_requests=None,
            max_mamba_cache_size=None,
        )
        self.config = SimpleNamespace(
            device="cuda",
            gpu_id=0,
            mambaish_config=object(),
            post_capture_kv_active=False,
            model_config=SimpleNamespace(is_multimodal=True),
            server_args=SimpleNamespace(
                kt_method="FP8", kt_gpu_prefill_token_threshold=2048
            ),
            _handle_max_mamba_cache=Mock(return_value=8.0),
            _dflash_draft_kv_ring_bytes=Mock(return_value=0),
        )
        overrides = dict(
            get_schedule=lambda: self.schedule,
            get_parallel=lambda: SimpleNamespace(
                launch_world_size=2,
                world_group=SimpleNamespace(cpu_group=None),
            ),
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
            get_exec=lambda: SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(full_prefill_max_req=None)
                    )
                )
            ),
            get_mm=lambda: SimpleNamespace(mm_feature_transport=None),
            get_memory=lambda: SimpleNamespace(enable_unified_memory=False),
            get_available_gpu_memory=Mock(return_value=11.53),
            get_device_memory_capacity=lambda _: 96 * 1024,
            pre_capture_activation_reserve_mb=lambda _: 10 * 1024,
            mm_runtime_reservation_gb=lambda **_: 0.0,
        )
        scope = patch.multiple(kcc, **overrides)
        scope.start()
        self.addCleanup(scope.stop)

    def profile(self):
        return kcc.KVCacheConfigurator._profile_available_bytes(self.config, 96.0)

    def test_negative_budget_fails_before_deriving_hybrid_slots(self):
        with self.assertRaisesRegex(ValueError, "remaining=-2.87 GB") as error:
            self.profile()
        self.config._handle_max_mamba_cache.assert_not_called()
        self.assertIn("available=11.53 GB", str(error.exception))
        self.assertIn("runtime_slack=14.40 GB", str(error.exception))
        self.assertIn("Raise --mem-fraction-static above 0.880", str(error.exception))

    def test_zero_budget_fails_before_deriving_hybrid_slots(self):
        self.schedule.mem_fraction_static = 0.875
        kcc.get_available_gpu_memory.return_value = 12.0
        with self.assertRaisesRegex(ValueError, "remaining=0.00 GB"):
            self.profile()
        self.config._handle_max_mamba_cache.assert_not_called()

    def test_activation_floor_cannot_be_recovered_by_static_fraction(self):
        self.schedule.mem_fraction_static = 0.95
        self.config.post_capture_kv_active = True
        kcc.get_available_gpu_memory.return_value = 7.13
        with self.assertRaisesRegex(ValueError, "alone cannot fix") as error:
            self.profile()
        self.config._handle_max_mamba_cache.assert_not_called()
        self.assertIn("activation_reserve_floor=10.00 GB", str(error.exception))
        self.assertIn("remaining=-2.87 GB", str(error.exception))
        self.assertNotIn("Raise --mem-fraction-static above", str(error.exception))

    def test_positive_budget_still_reserves_hybrid_state(self):
        self.schedule.mem_fraction_static = 0.9
        kcc.get_available_gpu_memory.return_value = 20.0
        self.assertEqual(self.profile(), 8 * (1 << 30))
        self.config._handle_max_mamba_cache.assert_called_once()
        self.assertAlmostEqual(
            self.config._handle_max_mamba_cache.call_args.args[0], 10.4
        )

    def test_oversized_explicit_state_pool_still_fails(self):
        kcc.get_available_gpu_memory.return_value = 20.0
        self.config._handle_max_mamba_cache.return_value = -1.0
        with self.assertRaisesRegex(ValueError, "Reduce --max-mamba-cache-size"):
            self.profile()

    def test_nonhybrid_budget_does_not_allocate_state(self):
        self.config.mambaish_config = None
        self.schedule.mem_fraction_static = 0.875
        kcc.get_available_gpu_memory.return_value = 20.0
        self.assertEqual(self.profile(), 8 * (1 << 30))
        self.config._handle_max_mamba_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
