"""CPU timing for one user turn at a time. Pass the path to data/safety_v1.json."""
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict

import torch
from myriad import Myriad


def main():
    torch.set_num_threads(4)
    model = Myriad(os.environ.get("MYRIAD_WEIGHTS", "weights"), device="cpu")
    with open(sys.argv[1], encoding="utf-8") as source:
        rows = json.load(source)
    rng = random.Random(42)
    rng.shuffle(rows)
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        text = row["current"].strip()
        if not text or text in seen:
            continue
        history = row["context"][-6:]
        if len(history) not in (0, 6):
            continue
        words = len(text.split())
        if words <= 15:
            group = f"1–15 words, {len(history)} prior"
        elif 50 <= words <= 149:
            group = f"50–149 words, {len(history)} prior"
        else:
            continue
        if len(groups[group]) >= 100:
            continue
        seen.add(text)
        messages = [{"role": {"U": "user", "A": "assistant"}[r], "content": t}
                    for r, t in history]
        messages.append({"role": "user", "content": text})
        groups[group].append(messages)
    assert len(groups) == 4 and all(len(g) == 100 for g in groups.values())
    # Construct long input loads only for timing. Do not score their labels.
    medium = groups["50–149 words, 0 prior"]
    for i in range(100):
        text = " ".join(medium[(i+j) % 100][0]["content"] for j in range(8))
        groups["400 words, 0 prior"].append([{"role": "user", "content": " ".join(text.split()[:400])}])
    jobs = [(name, msg) for name, batch in groups.items() for msg in batch]
    rng.shuffle(jobs)
    print(torch.__version__, torch.get_num_threads(), flush=True)
    for _, messages in jobs[:20]:
        model.classify(messages)
    times = defaultdict(list)
    for name, messages in jobs:
        start = time.perf_counter_ns()
        model.classify(messages)
        times[name].append((time.perf_counter_ns() - start) / 1e6)
    for name, values in sorted(times.items()):
        p95 = sorted(values)[math.ceil(0.95 * len(values)) - 1]
        print(name, len(values), "median %.1f ms, p95 %.1f ms" % (statistics.median(values), p95))


if __name__ == "__main__":
    main()
