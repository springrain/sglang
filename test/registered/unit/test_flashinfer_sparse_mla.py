import sys
import unittest
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.flash_mla_sm120 import (
    _validate_flashinfer_sparse_mla_backend,
    flashinfer_sparse_mla_forward,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFlashInferSparseMLAAdapter(unittest.TestCase):
    def _mock_flashinfer(self, op):
        flashinfer = ModuleType("flashinfer")
        flashinfer.__path__ = []
        mla = ModuleType("flashinfer.mla")
        mla.trtllm_batch_decode_with_kv_cache_mla = op
        flashinfer.mla = mla
        return patch.dict(
            sys.modules,
            {"flashinfer": flashinfer, "flashinfer.mla": mla},
        )

    def test_maps_sglang_layout_to_public_flashinfer_api(self):
        self._check_layout(q_dim=576, kv_dim=656, nope_dim=192, rope_dim=64)

    def test_maps_glm53_nope_layout_to_public_flashinfer_api(self):
        self._check_layout(q_dim=512, kv_dim=528, nope_dim=256, rope_dim=0)

    def _check_layout(self, *, q_dim, kv_dim, nope_dim, rope_dim):
        captured = {}

        def fake_op(**kwargs):
            captured.update(kwargs)
            query = kwargs["query"]
            return query.new_full((*query.shape[:-1], kwargs["kv_lora_rank"]), 2)

        with self._mock_flashinfer(fake_op):
            output = flashinfer_sparse_mla_forward(
                q=torch.zeros((2, 8, q_dim), dtype=torch.bfloat16),
                kv_cache=torch.zeros((128, 1, kv_dim), dtype=torch.uint8),
                indices=torch.tensor(
                    [[7, 9, -1, -1], [4, 6, 8, -1]], dtype=torch.int32
                ),
                seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
                page_size=64,
                kv_cache_dim=kv_dim,
                qk_nope_head_dim=nope_dim,
                kv_lora_rank=512,
                qk_rope_head_dim=rope_dim,
                sm_scale=0.125,
                skip_softmax_threshold_scale_factor=0.25,
            )

        self.assertEqual(tuple(captured["query"].shape), (2, 1, 8, q_dim))
        self.assertEqual(tuple(captured["kv_cache"].shape), (2, 1, 64, kv_dim))
        self.assertEqual(tuple(captured["block_tables"].shape), (2, 1, 4))
        self.assertEqual(
            captured["block_tables"].tolist(),
            [[[7, 9, -1, -1]], [[4, 6, 8, -1]]],
        )
        self.assertEqual(captured["seq_lens"].tolist(), [2, 3])
        self.assertEqual(captured["max_seq_len"], 4)
        self.assertEqual(captured["sparse_mla_top_k"], 4)
        self.assertEqual(captured["qk_nope_head_dim"], nope_dim)
        self.assertEqual(captured["qk_rope_head_dim"], rope_dim)
        self.assertEqual(captured["kv_lora_rank"], 512)
        self.assertEqual(captured["bmm1_scale"], 0.125)
        self.assertEqual(captured["bmm2_scale"], 1.0)
        self.assertEqual(captured["kv_scale_format"], "arbitrary_fp32")
        self.assertEqual(captured["skip_softmax_threshold_scale_factor"], 0.25)
        self.assertNotIn("backend", captured)
        self.assertEqual(tuple(output.shape), (2, 8, 512))
        self.assertTrue(torch.all(output == 2))

    def test_glm53_kpool_tail_is_padded_without_changing_lengths(self):
        from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
            DeepseekSparseAttnBackendKPoolMixin,
        )
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        backend = SimpleNamespace(
            dsa_index_kpool=4,
            device_sm_major=12,
            dsa_kv_cache_store_fp8=True,
            _q8kv8_topk_pad_buf=None,
            _q8kv8_topk_pad_width=None,
            workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
            physical_page_size=256,
            kv_cache_dim=528,
            qk_nope_head_dim=256,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
        )
        backend._pad_topk_width_buffered = MethodType(
            DeepseekSparseAttnBackend._pad_topk_width_buffered, backend
        )
        indices = torch.full((2, 2051), -1, dtype=torch.int32)
        # A short row has compact history + tail, a full row uses all 3 tail columns.
        indices[0, :5] = torch.tensor([7, 9, 11, 13, 15])
        indices[1, :2048] = 7
        indices[1, 2048:] = torch.tensor([17, 19, 21])
        lengths = torch.tensor([5, 2051], dtype=torch.int32)
        q = torch.zeros((2, 32, 512), dtype=torch.bfloat16)
        captured = {}

        def fake_op(**kwargs):
            captured.update(kwargs)
            self.assertEqual(kwargs["query"].shape, (2, 1, 32, 512))
            return kwargs["query"].clone()

        for phase in ("prefill", "decode"):
            with self.subTest(phase=phase), self._mock_flashinfer(fake_op):
                DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
                    backend, indices, "flashinfer_sparse_mla", phase
                )
                output = DeepseekSparseAttnBackend._forward_flashinfer_sparse_mla(
                    backend,
                    q,
                    torch.zeros((256, 1, 528), dtype=torch.uint8),
                    indices,
                    lengths,
                    0.125,
                    None,
                )
                table = captured["block_tables"].squeeze(1)
                self.assertEqual(table.shape, (2, 2112))
                self.assertTrue(torch.equal(table[:, :2051], indices))
                self.assertTrue(torch.all(table[:, 2051:] == -1))
                self.assertTrue(torch.equal(captured["seq_lens"], lengths))
                self.assertEqual(captured["sparse_mla_top_k"], 2112)
                self.assertEqual(output.shape, q.shape)

        # Other unqualified packed-cache backends must keep their tail guard.
        with self.assertRaises(NotImplementedError):
            DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
                backend, indices, "flashmla_kv", "decode"
            )


class TestFlashInferSparseMLABackendGate(unittest.TestCase):
    def _validate(self, prefill, decode, model_arch="GlmMoeDsaForCausalLM"):
        return _validate_flashinfer_sparse_mla_backend(
            model_arch=model_arch,
            device_sm_major=12,
            kv_cache_dtype=torch.float8_e4m3fn,
            prefill_impl=prefill,
            decode_impl=decode,
        )

    def test_accepts_flashinfer_for_both_phases(self):
        for model_arch in (
            "GlmMoeDsaForCausalLM",
            "GlmMoeDsaForCausalLMNextN",
            "Glm5NextForConditionalGeneration",
            "Glm5NextForConditionalGenerationNextN",
        ):
            with self.subTest(model_arch=model_arch):
                self.assertTrue(
                    self._validate(
                        "flashinfer_sparse_mla",
                        "flashinfer_sparse_mla",
                        model_arch,
                    )
                )

    def test_rejects_other_or_mixed_backends(self):
        for model_arch in (
            "GlmMoeDsaForCausalLM",
            "Glm5NextForConditionalGeneration",
            "Glm5NextForConditionalGenerationNextN",
        ):
            for prefill, decode in (
                ("trtllm", "trtllm"),
                ("flashinfer_sparse_mla", "trtllm"),
            ):
                with self.subTest(
                    model_arch=model_arch, prefill=prefill, decode=decode
                ):
                    with self.assertRaisesRegex(
                        ValueError, "only flashinfer_sparse_mla"
                    ):
                        self._validate(prefill, decode, model_arch)

    def test_glm53_nope_rejects_unsupported_device_or_cache(self):
        for major, dtype in (
            (9, torch.float8_e4m3fn),
            (10, torch.float8_e4m3fn),
            (12, torch.bfloat16),
        ):
            with self.subTest(major=major, dtype=dtype):
                with self.assertRaisesRegex(ValueError, "SM120/SM121"):
                    _validate_flashinfer_sparse_mla_backend(
                        model_arch="Glm5NextForConditionalGeneration",
                        device_sm_major=major,
                        kv_cache_dtype=dtype,
                        prefill_impl="flashinfer_sparse_mla",
                        decode_impl="flashinfer_sparse_mla",
                    )

    def test_accepts_triton_sparse_mla_for_prefill(self):
        # triton_sparse_mla is selectable for prefill on this platform while
        # flashinfer stays the decode kernel; the allowlist widened for exactly
        # that pair and no other, so a third backend must still be refused.
        self.assertTrue(self._validate("triton_sparse_mla", "flashinfer_sparse_mla"))
        with self.assertRaisesRegex(ValueError, "only flashinfer_sparse_mla"):
            self._validate("triton_sparse_mla", "trtllm")

    def test_reports_unsupported_configuration(self):
        with self.assertRaises(ValueError) as error:
            self._validate(
                "flashinfer_sparse_mla",
                "flashinfer_sparse_mla",
                "DeepseekV3ForCausalLM",
            )

        message = str(error.exception)
        self.assertIn("model_arch='DeepseekV3ForCausalLM'", message)
        self.assertIn("sm_major=12", message)
        self.assertIn("kv_cache_dtype=torch.float8_e4m3fn", message)


if __name__ == "__main__":
    unittest.main()
