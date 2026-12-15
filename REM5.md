# rem5 branch — what differs from upstream llama.cpp

This fork carries the rem5 inference engine for Apple M5, used by
[rem5-serve](https://github.com/jc58fwv8ds-hash/rem5-serve) and
[local-factory-for-mac](https://github.com/jc58fwv8ds-hash/local-factory-for-mac).

- Qwen4-35B-A3B (uncensored checkpoint) support and tuning for M5 / 32 GB
- PLE Q8, MTP draft (length 1) and ngram-simple speculative decoding
- Measured: ~40 tok/s normal tasks, 236-244 tok/s repetitive editing,
  top-1 agreement 98.92% (PLE Q8)
- M5 GPU instruction analysis behind these choices:
  [m5-isa-tools](https://github.com/jc58fwv8ds-hash/m5-isa-tools)
- Development reports, including failures:
  [factory-reports](https://github.com/jc58fwv8ds-hash/factory-reports)

Upstream README and license apply to the rest of the tree.
