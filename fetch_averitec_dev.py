"""Fetch official AVeriTeC dev.json and selectively extract per-claim knowledge stores via HTTP Range.

Avoids downloading the full 11.5 GB `dev_knowledge_store.zip` by reading only the ZIP central
directory and extracting the exact `<claim_id>.json` files needed for a stratified dev pilot.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

from models import VERDICT_CLASSES

DEV_JSON_URL = "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data/dev.json"
DEV_KS_ZIP_URL = (
    "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data_store/knowledge_store/dev_knowledge_store.zip"
)


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._pos = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content_range = resp.headers.get("Content-Range", "")
            self._size = int(content_range.split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._pos + size - 1, self._size - 1)
        if end < self._pos:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self._pos}-{end}"},
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                break
            except Exception:
                if attempt == 3:
                    raise
        self._pos += len(data)
        return data


def download_dev_json(dest: Path) -> list[dict]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading official AVeriTeC dev.json -> {dest} ...")
        urllib.request.urlretrieve(DEV_JSON_URL, dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def select_stratified_claims(raw_dev: list[dict], per_class: int) -> list[dict]:
    """Select `per_class` claims from each of the 4 AVeriTeC classes (preserving original indices)."""
    by_class: dict[str, list[dict]] = {cls: [] for cls in VERDICT_CLASSES}
    for idx, item in enumerate(raw_dev):
        label = str(item.get("label", "")).strip()
        if label in by_class and len(by_class[label]) < per_class:
            enriched = dict(item)
            enriched["claim_id"] = idx
            by_class[label].append(enriched)

    selected: list[dict] = []
    # Interleave across classes so even partial runs stay balanced.
    for i in range(per_class):
        for cls in VERDICT_CLASSES:
            if i < len(by_class[cls]):
                selected.append(by_class[cls][i])
    return selected


def extract_knowledge_stores(claim_ids: list[int], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [cid for cid in claim_ids if not (out_dir / f"{cid}.json").exists()]
    if not missing:
        print(f"All {len(claim_ids)} knowledge store files already present in {out_dir}.")
        return

    print(f"Reading remote ZIP index from {DEV_KS_ZIP_URL} ...")
    remote = _HTTPRangeFile(DEV_KS_ZIP_URL)
    with zipfile.ZipFile(remote) as zf:
        name_map: dict[str, str] = {}
        for member in zf.namelist():
            base = Path(member).name
            if base.endswith(".json"):
                name_map[base] = member

        for cid in missing:
            target_name = f"{cid}.json"
            member = name_map.get(target_name)
            if not member:
                print(f"  [WARN] {target_name} not found in remote ZIP.")
                continue
            dest = out_dir / target_name
            data = zf.read(member)
            dest.write_bytes(data)
            print(f"  Extracted {target_name} ({len(data) / (1024 * 1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch stratified AVeriTeC dev pilot via HTTP Range.")
    parser.add_argument("--out-dir", type=str, default="data/averitec_dev")
    parser.add_argument("--per-class", type=int, default=3, help="Claims per AVeriTeC class (default: 3 -> 12 total).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dev = download_dev_json(out_dir / "dev.json")
    print(f"Loaded official dev.json: {len(raw_dev)} total claims.")

    # Print full dev class distribution
    counts: dict[str, int] = {}
    for item in raw_dev:
        lbl = str(item.get("label", ""))
        counts[lbl] = counts.get(lbl, 0) + 1
    print("Full dev.json class distribution:", counts)

    selected = select_stratified_claims(raw_dev, per_class=args.per_class)
    subset_name = f"dev_stratified_{len(selected)}.json"
    subset_path = out_dir / subset_name
    subset_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(selected)} stratified claims -> {subset_path}")

    claim_ids = [int(c["claim_id"]) for c in selected]
    print("Selected claim_ids:", claim_ids)
    extract_knowledge_stores(claim_ids, out_dir / "knowledge_store")


if __name__ == "__main__":
    main()
