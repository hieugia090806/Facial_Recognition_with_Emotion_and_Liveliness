"""Identity registry: the table of enrolled people and their embeddings.

Layout (Suggested Architecture, Section 7), inside ``registry_data/``:

* ``identities.csv``  ID, Name, Image, Status, embedding_file
* ``embeddings/<ID>.npy``  the mean raw embedding of the person's enrollment images

Status is ``old member`` for people enrolled from the dataset and ``new member`` for people
enrolled at runtime. Only embeddings are stored, never photos (Image is left empty unless
``store_reference_image`` is enabled), because faces are personal data.
"""
from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

FIELDS = ["ID", "Name", "Image", "Status", "embedding_file"]
OLD_MEMBER, NEW_MEMBER = "old member", "new member"


@dataclass
class Identity:
    id: str
    name: str
    status: str
    embedding_file: str
    image: str = ""


class IdentityRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.table = self.root / "identities.csv"
        self.emb_dir = self.root / "embeddings"
        self._lock = threading.Lock()
        self.identities: list[Identity] = []
        self.embeddings = np.zeros((0, 0), np.float32)
        self.reload()

    # ------------------------------------------------------------------ storage
    def reload(self) -> None:
        self.identities, rows = [], []
        if self.table.exists():
            with open(self.table, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    path = self.root / r["embedding_file"]
                    if not path.exists():
                        continue                         # skip rows whose embedding is missing
                    self.identities.append(Identity(r["ID"], r["Name"], r["Status"], r["embedding_file"], r.get("Image", "")))
                    rows.append(np.load(path).astype(np.float32).ravel())
        self.embeddings = np.stack(rows) if rows else np.zeros((0, 0), np.float32)

    def _write_table(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.table.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for i in self.identities:
                w.writerow({"ID": i.id, "Name": i.name, "Image": i.image, "Status": i.status, "embedding_file": i.embedding_file})
        tmp.replace(self.table)                          # atomic: the table is never half written

    # ------------------------------------------------------------------ queries
    def __len__(self) -> int:
        return len(self.identities)

    def next_id(self) -> str:
        nums = [int(i.id) for i in self.identities if i.id.isdigit()]
        return f"{(max(nums) + 1) if nums else 1:04d}"

    def find_by_name(self, name: str) -> Optional[Identity]:
        key = name.strip().casefold()
        return next((i for i in self.identities if i.name.strip().casefold() == key), None)

    def best_match(self, scores: np.ndarray) -> tuple[Optional[Identity], float]:
        """Identity with the highest score (scores are aligned with ``self.identities``)."""
        if len(self.identities) == 0 or scores.size == 0:
            return None, float("-inf")
        k = int(np.argmax(scores))
        return self.identities[k], float(scores[k])

    # ------------------------------------------------------------------ updates
    def add(self, name: str, embedding: np.ndarray, status: str = NEW_MEMBER, image: str = "") -> Identity:
        """Append one identity and save its embedding (thread safe)."""
        with self._lock:
            ident_id = self.next_id()
            self.emb_dir.mkdir(parents=True, exist_ok=True)
            rel = f"embeddings/{ident_id}.npy"
            emb = np.asarray(embedding, np.float32).ravel()
            np.save(self.root / rel, emb)
            ident = Identity(ident_id, name.strip(), status, rel, image)
            self.identities.append(ident)
            self.embeddings = emb[None] if self.embeddings.size == 0 else np.vstack([self.embeddings, emb])
            self._write_table()
            return ident

    def remove(self, ident_id: str) -> bool:
        with self._lock:
            idx = next((k for k, i in enumerate(self.identities) if i.id == ident_id), None)
            if idx is None:
                return False
            (self.root / self.identities[idx].embedding_file).unlink(missing_ok=True)
            del self.identities[idx]
            self.embeddings = np.delete(self.embeddings, idx, axis=0) if len(self.identities) else np.zeros((0, 0), np.float32)
            self._write_table()
            return True
