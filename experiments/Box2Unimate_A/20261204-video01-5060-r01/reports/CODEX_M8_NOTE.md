# M8 execution note

Ran bash scripts/run_all.sh --initialize-checksums from the experiment root, then replayed the verify command with bash scripts/run_all.sh. Both commands use CPU, the established conda interpreter and Beijing timestamps. Actual process exits and check details are recorded in logs/run_all.log, logs/m8_runner.log, logs/verify_all.log and logs/m8_status.json. Prior stage files were audited in place. Export structure checks reuse the recorded M6 re-import results and independently inspect the files.

The initial verifier exited 1. It had an incompatible nanosecond timestamp parser and assumed a ninth window. Its checksum readback also caught an in-progress edit to FAILURES.md. A concurrent edit to the shell entry point caused that initial wrapper invocation to exit 2. The corrected replay ran against frozen deliverables with refreshed checksum entries for M7/M8 files only.
