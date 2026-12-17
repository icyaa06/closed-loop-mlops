# Conference development runner — Notebook 10

This is the fixed-M0 matrix A, not independent initial trainings. The official test remains locked. Do not write into Notebook 01–09 folders. Use the existing Python environment from the repository root. New immutable protocol and matrix are generated only after the real environment/manifest/checkpoint audit. Matrix B (independent initial training) is planned for Notebook 15; do not fabricate those checkpoints.

PowerShell:
```powershell
cd .
$py = '.\.venv\Scripts\python.exe'
& $py -m jupyterlab
# After running the module installation cell in Notebook 10:
& $py -m unittest discover -s tests -p test_multiseed_runner.py -v
& $py -m src.run_experiments --help
& $py -m src.run_experiments plan
& $py -m src.run_experiments validate
# Choose actual run_id from plan, not a guessed ID:
& $py -m src.run_experiments run --run-id YOUR_RUN_ID --resume --max-windows 2
& $py -m src.run_experiments run --run-id YOUR_RUN_ID --resume
& $py -m src.run_experiments summarize --scenario recurring
```

Run one writer at a time; do not run notebook and CLI concurrently. Stale .writer.lock after an OS-level kill requires manual verification that no process is using the run before removing the lock. Interruptions before journal prepare repeat the attempt from the same committed parent; after prepare/commit, recovery completes the decision without retraining. No intra-epoch resume. A source/hash mismatch requires inspection, not editing the old protocol or deleting artifacts. For later scenarios use actual plan IDs; no automatic triggered/MMD experiments are implemented here. Training errors stop the run; no failed candidate is deployed. No `READY` if any expected run is missing. Timings are measured stage costs, not full latency. Diagnostic caches may reduce measured new evaluation costs; do not compare cached timings as end-to-end latency. Seed 7 is tuning-exposed; paired descriptive contrasts are not independent significance tests.
