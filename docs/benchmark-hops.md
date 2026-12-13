# Common-dev /benchmark

Run common-dev and type /benchmark in the interactive CLI. Ten greedy prompts
report time to first token, end-to-end throughput and total latency. The summary
shows average processing and transfer overhead per layer window, the actual
chain or sequential route mode, and warm RTT probes from the benchmark client
to each peer. Transfer overhead is total call time minus the remote handler's
reported wall time and includes serialization, queueing, and transport; it is
not a pure wire latency measurement. Chain-capable upgraded peers return a
bounded timing row for each actual hop. Mixed-version chains report an opaque
aggregate instead of attributing downstream processing to the first hop.

For a clean multi-device comparison, update/restart every participating node
before running the benchmark. Model output, credentials and peer addresses
are not included in timing rows.
