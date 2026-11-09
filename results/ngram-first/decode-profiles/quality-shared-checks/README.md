Blinded independent review checks. No mode identities are recorded.

Interpreter recorded in interpreter.txt: Python 3.14.4.

Run from /opt/radiance:

```sh
python3 results/ngram-first/decode-profiles/quality-shared-checks/case101-contract-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case102-example-check.py
```

The case101 script extracts implementation code before `import pytest` from each blinded answer, without modifying it. Events and explicit callback barriers arrange three shared scenarios. The case102 script validates explicit schedules, not an executable exact solver. Saved stdout is in the corresponding results text files. No external dependencies are required.

Additional pairs:

```sh
python3 results/ngram-first/decode-profiles/quality-shared-checks/case103-contract-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case104-example-check.py
```

Case103 adapts constructor keyword spelling only; implementation code remains unchanged. Its stderr warning is preserved separately. Case104 reuses the standard-library schedule helper in case102_example_helper.py. Corresponding stdout files record the executed results.

Final pairs:

```sh
python3 results/ngram-first/decode-profiles/quality-shared-checks/case105-original-contract-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case105-contract-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case105-replacement-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case106-example-check.py
```

Case105's original common scenarios adapt only ttl/default_ttl keyword spelling. The extended check adds cancellation-settlement and completed-future retention. The separate A replacement check coordinates cancellation cleanup with Events and demonstrates a replacement KeyError. Case106 checks supplied schedules against the same feasibility helper. Corresponding stdout/stderr are preserved. All scripts use only the standard library on the interpreter version recorded above.
