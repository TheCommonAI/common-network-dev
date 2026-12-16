# Experimental Bonsai 27B speculation

The distributed MLX/NF4 runtime does not implement Prism's native DSpark or GGUF MTP head. DSpark requires intermediate hidden-state taps across peers and MTP requires the matching model and draft-head runtime. Do not load either as an ordinary causal drafter.

The existing recurrent rollback verifier is enabled by default for Bonsai 27B and Bonsai 2 27B. Start the coordinating node with `common-dev join --network bonsai-27b` and your usual flags. This tries the separate Qwen3.5-0.8B family proxy, not DSpark. Tokenizers must match exactly and all peers must advertise recurrent rollback and chain support. Greedy requests only; if compatibility or loading fails, generation remains plain. No change to manifest or model weights. Compare `/benchmark` against a run with drafting disabled. Real-model token equality and speed still need live verification. Use `COMMONNET_BONSAI_DRAFT=0`, `COMMONNET_DRAFT=0`, or `--no-draft` to disable.

Explicit packed Ternary Bonsai 27B windows can use available VRAM beyond the conservative automatic placement reserve, keeping at least 0.5 GiB headroom. The actual free VRAM and planning budget are printed separately. No adjustment applies to unpacked NF4, automatic placement, or an explicit `--stage-gib` cap. Runtime memory may still exceed estimates.

On the coordinating machine, run the live benchmark against a seed that can discover both stages. With the fused CUDA kernel enabled, compare `--draft-k 2`, `--draft-k 4`, and `--draft-k 7` to keep verification within the kernel's eight-token batch limit.

```sh
python -m commonnet.bench --live "$PEER_URL" --draft --draft-k 4 --prompt-lens 16,256 --new-tokens 48 --repeats 3
```

The report compares greedy token IDs, acceptance, whole-request throughput, and throughput after the first token. Count a run as a speculation test only when it proposes draft tokens and reports exact output parity. A local rollback test alone cannot establish parity across both stages.

On Apple Silicon, `COMMONNET_MLX_GDN_KERNEL=1` enables MLX-LM's fused Metal recurrence for hybrid layers. Measure prefill and decode separately, since their speedups vary by context length and batch size. The fused recurrence uses a different floating-point accumulation order, so compare end-to-end greedy outputs before adopting it. Leave the variable unset for the existing numerical path.
