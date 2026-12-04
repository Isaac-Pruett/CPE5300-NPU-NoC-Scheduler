# Scheduler regression tests

These tests cover configuration validation, workload generation, scheduling, and runner behavior. They were originally LLM-generated and should be maintained alongside the code they exercise.

Run the configuration and many-request runner tests from `scheduler/`:

```sh
PYTHONPATH=.:tests python3 -m unittest test_configuration test_prefill_decode_many_runner
```

The many-request runner tests use `generic_8rank` and mock binary lookup, so they do not require ASTRA binaries or a bridge revision marker. Configuration validation and CLI rejection tests also run without a simulator; the hardware simulation test is skipped unless both ASTRA backends are available.

Removed incast workload names and `--network-policy` are covered as rejected CLI inputs, not supported features.
