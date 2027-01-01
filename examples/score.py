"""Score one message locally. Run from the repository root after installation."""
import json
import os
from pathlib import Path
from myriad import Myriad


def main():
    folder = Path(os.environ.get("MYRIAD_WEIGHTS", "weights"))
    if not folder.is_dir():
        raise SystemExit("Place the model files in weights/ or set MYRIAD_WEIGHTS.")
    message = input("Message: ").strip()
    if not message:
        raise SystemExit("Enter a nonempty message.")
    result = Myriad.from_pretrained(folder).classify(message)
    reading = result["self_harm"]
    print(json.dumps({"model": result["model"], "preset": result["preset"],
                      **{k: reading[k] for k in ("score", "cutoff", "flag")}}, indent=2))


if __name__ == "__main__":
    main()
