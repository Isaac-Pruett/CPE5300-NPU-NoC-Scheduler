`event_model.py`: Python class representation of an event or event trace, to be serialized to chakra protobuf schema-lang and to be used by schedulers.

`speculative_decode.py`: Generates a synthetic speculative-decoding workload for ASTRA-sim, modeling draft-token generation, target verification, and communication between two ranks. Selected with `--workload speculative`.
