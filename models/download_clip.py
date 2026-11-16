#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--out", default="models/clip-vit-base-patch16")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing local copy")
    args = parser.parse_args()

    out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    marker = out / "config.json"
    if marker.exists() and not args.force:
        print(f"Already present: {out} (use --force to replace it)")
        return 0

    from transformers import CLIPModel, CLIPProcessor

    print(f"Downloading {args.model} ...", flush=True)
    model = CLIPModel.from_pretrained(args.model)
    processor = CLIPProcessor.from_pretrained(args.model)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)

    # Verify exactly the call the server makes: local folder, no Hub lookup.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    CLIPModel.from_pretrained(out, local_files_only=True)
    CLIPProcessor.from_pretrained(out, local_files_only=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Saved and verified offline copy in {out} ({size / 1e6:.0f} MB)")
    print("config/server.yaml already points at it with model.fast_clip_dir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
