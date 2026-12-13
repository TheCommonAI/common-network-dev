# Experimental Bonsai 27B speculation

The distributed MLX/NF4 runtime does not implement Prism's native DSpark or GGUF MTP head. DSpark requires intermediate hidden-state taps across peers and MTP requires the matching model and draft-head runtime. Do not load either as an ordinary causal drafter.

For an opt-in test of the existing recurrent rollback verifier, start the coordinating node with `COMMONNET_BONSAI_DRAFT=1 common-dev join --network bonsai-27b` and your usual flags. This tries the separate Qwen3.5-0.8B family proxy, not DSpark. Tokenizers must match exactly and all peers must advertise recurrent rollback and chain support. Greedy requests only; if compatibility or loading fails, generation remains plain. No change to manifest or model weights. Compare `/benchmark` against the unmodified run, and verify real token equality before enabling by default. Use `COMMONNET_DRAFT=0` to disable.

Explicit packed Ternary Bonsai 27B windows can use available VRAM beyond the conservative automatic placement reserve, keeping at least 0.5 GiB headroom. The actual free VRAM and planning budget are printed separately. No adjustment applies to unpacked NF4, automatic placement, or an explicit `--stage-gib` cap. Runtime memory may still exceed estimates.
