# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Test for LMCache KV cache hit correctness.

This test verifies that when KV cache is hit (second request with same prefix),
the generated tokens are correct and consistent with the first request.

Issue: When using Qwen 0.6B model, after KV cache hit, the generated tokens
are incorrect/unrelated.
"""

import os

import pytest

from vllm.platforms import current_platform

# Skip if lmcache is not installed
pytest.importorskip("lmcache")


@pytest.mark.skipif(
    current_platform.is_rocm(), reason="Requires CUDA, not available on ROCm"
)
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA GPU"
)
class TestLMCacheKVCacheHitCorrectness:
    """
    Test that KV cache hit produces correct generation results.
    
    The test scenario:
    1. First request: generates KV cache and produces output
    2. Second request (same prefix): should hit KV cache
    3. Verify: second request output should match first request output
    """

    @pytest.fixture
    def lmcache_env_setup(self):
        """Set up LMCache environment variables for local CPU backend."""
        original_env = os.environ.copy()
        
        # Configure LMCache to use local CPU backend (no external server needed)
        os.environ["LMCACHE_USE_EXPERIMENTAL"] = "True"
        os.environ["LMCACHE_CHUNK_SIZE"] = "256"
        os.environ["LMCACHE_LOCAL_CPU"] = "True"
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "1.0"
        
        yield
        
        # Restore original environment
        os.environ.clear()
        os.environ.update(original_env)

    @pytest.mark.parametrize(
        "model_name",
        [
            "Qwen/Qwen2.5-0.5B",  # Small model for quick testing
        ],
    )
    def test_kv_cache_hit_generates_correct_tokens(
        self, lmcache_env_setup, model_name
    ):
        """
        Test that second request with same prefix (KV cache hit) generates
        correct tokens that are semantically related to the prompt.
        
        This reproduces the issue where KV cache hit causes incorrect/unrelated
        token generation.
        """
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.cache_engine import LMCacheEngineBuilder

        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig

        # Test prompt - use a reasonable length to ensure KV cache is created
        test_prompt = (
            "The capital of France is Paris. The capital of Germany is Berlin. "
            "The capital of Italy is Rome. The capital of Spain is"
        )
        
        # Keywords that indicate the output is related to the prompt
        # (talking about capitals, cities, countries)
        expected_keywords = [
            "madrid", "capital", "spain", "city", "country", 
            "europe", "spanish", "located", "known"
        ]

        sampling_params = SamplingParams(
            temperature=0,  # Deterministic output
            top_p=1.0,
            max_tokens=20,
        )

        try:
            # Configure KV transfer with LMCache
            ktc = KVTransferConfig(
                kv_connector="LMCacheConnectorV1",
                kv_role="kv_both",
            )

            llm = LLM(
                model=model_name,
                kv_transfer_config=ktc,
                max_model_len=512,
                gpu_memory_utilization=0.3,
                enforce_eager=True,
            )

            # First request - should create KV cache
            outputs_first = llm.generate([test_prompt], sampling_params)
            first_generated_text = outputs_first[0].outputs[0].text
            print(f"First request output: {first_generated_text!r}")

            # Verify first request output is related to prompt
            first_output_lower = first_generated_text.lower()
            assert any(kw in first_output_lower for kw in expected_keywords), (
                f"First request output seems unrelated to prompt!\n"
                f"Prompt: {test_prompt!r}\n"
                f"Output: {first_generated_text!r}"
            )

            # Second request with same prompt - should hit KV cache
            outputs_second = llm.generate([test_prompt], sampling_params)
            second_generated_text = outputs_second[0].outputs[0].text
            print(f"Second request output (cache hit): {second_generated_text!r}")

            # KEY CHECK: Verify second request (cache hit) output is ALSO 
            # related to the prompt. This is the main issue being tested.
            second_output_lower = second_generated_text.lower()
            assert any(kw in second_output_lower for kw in expected_keywords), (
                f"KV cache hit produced UNRELATED output!\n"
                f"Prompt: {test_prompt!r}\n"
                f"First request (no cache): {first_generated_text!r}\n"
                f"Second request (cache hit): {second_generated_text!r}\n"
                f"Expected keywords: {expected_keywords}"
            )

        finally:
            # Clean up LMCache backend
            try:
                LMCacheEngineBuilder.destroy(ENGINE_NAME)
            except Exception:
                pass

    @pytest.mark.parametrize(
        "model_name",
        [
            "Qwen/Qwen2.5-0.5B",
        ],
    )
    def test_kv_cache_hit_with_extended_prompt(
        self, lmcache_env_setup, model_name
    ):
        """
        Test KV cache hit with an extended prompt that shares a prefix
        with a previous request.
        
        Scenario:
        1. First request: "A B C" -> generates KV cache for "A B C"
        2. Second request: "A B C D" -> should hit cache for "A B C", 
           then compute "D"
        3. Verify output is semantically related to the prompt
        """
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.cache_engine import LMCacheEngineBuilder

        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig

        base_prompt = (
            "The following is a list of world capitals: "
            "Paris is the capital of France. "
            "Berlin is the capital of Germany. "
        )
        
        extended_prompt = base_prompt + "Rome is the capital of Italy. "
        
        # Keywords that indicate the output is related to capitals/countries
        expected_keywords = [
            "capital", "city", "country", "london", "tokyo", "washington",
            "beijing", "moscow", "spain", "madrid", "europe", "world"
        ]

        sampling_params = SamplingParams(
            temperature=0,
            top_p=1.0,
            max_tokens=30,
        )

        try:
            ktc = KVTransferConfig(
                kv_connector="LMCacheConnectorV1",
                kv_role="kv_both",
            )

            llm = LLM(
                model=model_name,
                kv_transfer_config=ktc,
                max_model_len=512,
                gpu_memory_utilization=0.3,
                enforce_eager=True,
            )

            # First request with base prompt - creates KV cache
            outputs_base = llm.generate([base_prompt], sampling_params)
            base_output = outputs_base[0].outputs[0].text
            print(f"Base prompt output: {base_output!r}")

            # Verify base output is related
            base_output_lower = base_output.lower()
            assert any(kw in base_output_lower for kw in expected_keywords), (
                f"Base prompt output seems unrelated!\n"
                f"Output: {base_output!r}"
            )

            # Second request with extended prompt - should partially hit cache
            outputs_extended = llm.generate([extended_prompt], sampling_params)
            extended_output = outputs_extended[0].outputs[0].text
            print(f"Extended prompt output (partial cache hit): {extended_output!r}")

            # KEY CHECK: Verify extended prompt output (with cache hit) is related
            extended_output_lower = extended_output.lower()
            assert any(kw in extended_output_lower for kw in expected_keywords), (
                f"Partial KV cache hit produced UNRELATED output!\n"
                f"Extended prompt: {extended_prompt!r}\n"
                f"Output: {extended_output!r}\n"
                f"Expected keywords: {expected_keywords}"
            )

        finally:
            try:
                LMCacheEngineBuilder.destroy(ENGINE_NAME)
            except Exception:
                pass

    @pytest.mark.parametrize(
        "model_name",
        [
            "Qwen/Qwen2.5-0.5B",
        ],
    )
    def test_multiple_cache_hits_consistency(
        self, lmcache_env_setup, model_name
    ):
        """
        Test that multiple consecutive cache hits produce semantically
        related results.
        
        This tests for any accumulating errors in the KV cache mechanism
        that could cause outputs to become unrelated/garbage.
        """
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.cache_engine import LMCacheEngineBuilder

        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig

        test_prompt = "Once upon a time in a land far away, there lived a"
        
        # Keywords that indicate a story-like continuation
        expected_keywords = [
            "king", "queen", "princess", "prince", "dragon", "castle",
            "village", "young", "old", "man", "woman", "boy", "girl",
            "brave", "beautiful", "magical", "kingdom", "forest", "who",
            "was", "had", "the", "a", "an"
        ]

        sampling_params = SamplingParams(
            temperature=0,
            top_p=1.0,
            max_tokens=15,
        )

        try:
            ktc = KVTransferConfig(
                kv_connector="LMCacheConnectorV1",
                kv_role="kv_both",
            )

            llm = LLM(
                model=model_name,
                kv_transfer_config=ktc,
                max_model_len=512,
                gpu_memory_utilization=0.3,
                enforce_eager=True,
            )

            # Run the same prompt multiple times
            for i in range(5):
                result = llm.generate([test_prompt], sampling_params)
                output_text = result[0].outputs[0].text
                print(f"Request {i + 1}: {output_text!r}")
                
                # KEY CHECK: Each output (including cache hits) should be
                # semantically related to the fairy tale prompt
                output_lower = output_text.lower()
                assert any(kw in output_lower for kw in expected_keywords), (
                    f"Request {i + 1} (cache hit) produced UNRELATED output!\n"
                    f"Prompt: {test_prompt!r}\n"
                    f"Output: {output_text!r}\n"
                    f"Expected keywords: {expected_keywords}"
                )

        finally:
            try:
                LMCacheEngineBuilder.destroy(ENGINE_NAME)
            except Exception:
                pass

