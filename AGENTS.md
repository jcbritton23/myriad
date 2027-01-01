# Integrating MYRIAD

1. Read README.md and docs/Integration.md. Use a local virtual environment and the model revision paired with this release. Keep weights outside version control.
2. Run `python -m unittest discover -s tests` with MYRIAD_WEIGHTS set to the local model directory. Run `python examples/read_turn.py` in the installed environment.
3. Send the current user message and recent conversation in chronological order. Keep conversations separate. Use fictional examples for tests. Keep message text and secrets out of logs.
4. Test a short answer after a question, an ordinary message, a missing response and a service failure. Treat failures as unavailable. Preserve existing safeguards. Never trigger emergency contact from a score alone.
5. Report the model revision, cutoff, checks performed and remaining limitations. Distinguish the standalone score from any downstream policy or Lean output.
