# Watch Your Norms: experimental Qwen4 routing (CUDA)

Opt-in implementation of token alpha from [Watch Your Norms](https://arxiv.org/abs/2612.13386).
For a qwen4exp GGUF trained with eight routed experts per token, set:
- STRATA_W1_TOP_K=4, 6, 8, 12 or 16. Unset leaves the original engine unchanged.
- STRATA_W1_NORM=1 (default) applies token alpha. Set 0 for the same expert count without correction.

The original GGUF, expert pack, PLE, sampler, and DFlash2 draft remain unchanged.
Only the selected routed experts are scaled; the shared expert is not.
At k=8 the original router is retained. The changed-k CUDA router is used in
prefill, single decode, and speculative target verification. The original fused
router/plan is bypassed on those experimental configurations.

Build with the regular CUDA CMake preset, for example on Windows from the x64
Visual Studio developer prompt:
    cmake --preset win-msvc-cuda-native -DCMAKE_CUDA_ARCHITECTURES=120a
    cmake --build --preset win-msvc-cuda-native --target strata

Validation on RTX 5060 Ti 16GB, CUDA 12.8, Windows:
- CUDA graph capture/replay and CPU-reference IDs/weights: 10 settings
  (k=4/6/8/12/16, alpha on/off), nine rows each, including equal logits.
  Max absolute weight error 3.91e-8.
- SC117 GSQ-RCO IQ3_XXS, 16 experts with correction, 131072 context,
  NVFP4 KV, DFlash2 spec=6: model ready in 38.2 s, HTTP 200,
  answered 2+2 as 4 (18 generated tokens incl. reasoning).
- This is a smoke test, not an accuracy or throughput benchmark.
- No other backend or expert-count/model end-to-end comparison was run.
