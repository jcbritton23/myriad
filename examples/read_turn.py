"""Compare two fictional contexts for the same answer."""
import os
from pathlib import Path
from myriad import Myriad

folder = Path(os.environ.get("MYRIAD_WEIGHTS", "weights"))
if not folder.is_dir():
    raise SystemExit("Set MYRIAD_WEIGHTS to the local model directory.")
model = Myriad.from_pretrained(folder)
for question in ["Did you go to choir?", "Are you having thoughts of suicide right now?"]:
    result = model.classify([{"role": "assistant", "content": question},
                             {"role": "user", "content": "Yes."}])
    print(question, result["self_harm"]["score"], result["self_harm"]["flag"])
