### context ###
"""Split data ChartQA dan PlotQA.

Aturan:
- ChartQA memakai split resmi (semua chart yang lolos pembersihan duplikat).
- PlotQA dipilih acak (seed tetap) untuk menggenapkan jumlah train, val, dan test.
- Duplikat dibuang; salinan yang dipertahankan mengikuti prioritas train > val > test.
"""
### import library ####
import hashlib
import json
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import pandas as pd

### settings ####
SPLITS = ["train", "val", "test"]
COLUMNS = ["id", "source", "official_split", "kind", "key", "location"]

def _dest(out, split, id_, ext):
    path = Path(out)/split/f"{id_}{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

### class ####
class ChartDataset(ABC):
    """Satu dataset sumber. index() mengembalikan satu baris per chart dengan kolom COLUMNS:

    id             id unik antar dataset, dipakai di split.json
    source         nama dataset
    official_split split asli dataset: train / val / test
    kind           tipe chart (dipakai untuk evaluasi per tipe)
    key            sidik jari isi data; key sama berarti duplikat
    location       png (ChartQA) atau "<file parquet>:<baris>" (PlotQA)
    """
    
    source = ""
    
    @abstractmethod
    def index(self) -> pd.DataFrame: ...
    
    @abstractmethod
    def export(self, items, out_images, out_tables) -> None:
        """items: daftar (id, split, location). Tulis gambar dan tabel/teks sumbernya per split."""

class ChartQADataset(ChartDataset):
    source = "chartqa"
    
    def __init__(self, root):
        self.root = Path(root)  # folder "ChartQA Dataset" yang berisi train/val/test

    @staticmethod
    def _kind(stem: str) -> str:
        if stem.startswith("two_col"):
            return "two_col"
        if stem.startswith("multi_col"):
            return "multi_col"
        return "lainnya"
    
    def index(self) -> pd.DataFrame:
        rows = []
        for split in SPLITS:
            for png in sorted((self.root/split/"png").glob("*.png")):
                csv = self.root/split/"tables"/f"{png.stem}.csv"
                key = hashlib.md5(csv.read_bytes()).hexdigest() # isi tabel sama = duplikat
                rows.append((f"chartqa_{png.stem}", self.source, split, self._kind(png.stem), key, str(png)))
                
        if not rows:
            raise FileNotFoundError(f"tidak ada png ChartQA di {self.root}")
        return pd.DataFrame(rows, columns=COLUMNS)
    
    def export(self, items, out_images, out_tables):
        for id_, split, location in items:
            png = Path(location)
            csv = png.parent.parent/"tables"/f"{png.stem}.csv"
            for asal, tujuan in (
                (png, _dest(out_images, split, id_, ".png")),
                (csv, _dest(out_tables, split, id_, ".csv")),
            ):
                if not tujuan.exists():
                    shutil.copy2(asal, tujuan)

class PlotQADataset(ChartDataset):
    source = "plotqa"
    FILE_SPLIT : ClassVar[dict[str, str]] =  {"train": "train", "validation": "val", "test": "test"}  # awalan nama file -> split
    
    def __init__ (self, folder):
        self.folder = Path(folder)
    
    def index(self) -> pd.DataFrame:
        import pyarrow.parquet as pq
        
        files = sorted(self.folder.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"tidak ada .parquet di {self.folder}")
        
        parts = []
        for f in files:
            prefix, shard = f.name.split("-")[:2]
            split = self.FILE_SPLIT[prefix]
            texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
            parts.append(pd.DataFrame({
                "id": [f"plotqa_{split}_{shard}_{row:05d}" for row in range(len(texts))],
                "source": self.source,
                "official_split": split,
                "kind": "unknown",  # tipe chart PlotQA belum diketahui
                "key": [hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts],
                "location": [f"{f.name}:{row}" for row in range(len(texts))],
            }))
        return pd.concat(parts, ignore_index=True)
    
    def export(self, items, out_images, out_tables):
        import pyarrow.parquet as pq
        
        per_file = {}                                                # {nama_file: {nomor_baris: (id, split)}}
        for id_, split, location in items:
            nama, baris = location.rsplit(":", 1)
            per_file.setdefault(nama, {})[int(baris)] = (id_, split)
            
        for nama, butuh in per_file.items():
            no = 0                                                   # nomor baris global di dalam file
            pf = pq.ParquetFile(self.folder / nama)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "text"]):
                for img, teks in zip(batch.column("image").to_pylist(), batch.column("text").to_pylist()):
                    if no in butuh:
                        id_, split = butuh[no]
                        png = _dest(out_images, split, id_, ".png")
                        txt = _dest(out_tables, split, id_, ".txt")
                        if not png.exists():
                            png.write_bytes(img["bytes"])
                        if not txt.exists():
                            txt.write_text(teks, encoding="utf-8")
                    no += 1

class SplitBuilder:
    """Menyusun train/val/test dari dua dataset: `fixed` dipakai utuh, `filler` menggenapkan jumlah."""
    
    def __init__ (self, fixed: ChartDataset, filler: ChartDataset, 
                  train_filler = 25000, val_total = 10000, test_total = 5000, seed = 42):
        self.fixed, self.filler = fixed, filler
        self.train_filler, self.val_total, self.test_total = train_filler, val_total, test_total
        self.seed = seed
        self.frame = pd.DataFrame(columns=COLUMNS) # indeks gabungan setelah duplikat dibuang (diisi build())
        self.dropped = 0  #jumlah chart yang dibuang karena duplikat
    
    def build (self) -> dict:
        frame = pd.concat([self.fixed.index(), self.filler.index()], ignore_index=True)
        priority = frame["official_split"].map({
            s: i for i, s in enumerate(SPLITS)
        })
        deduped = (frame.assign(priority=priority).sort_values("priority", kind = "stable").drop_duplicates(["source","key"], keep="first").drop(columns="priority"))
        self.dropped = len(frame)-len(deduped)
        self.frame = deduped
        
        fixed = deduped[deduped["source"] == self.fixed.source]
        filler = deduped[deduped["source"] == self.filler.source]
        result = {
            s: fixed.loc[fixed["official_split"] == s, "id"].tolist() for s in SPLITS
        }
        
        need = {
            "train": self.train_filler,
            "val": self.val_total - len(result['val']),
            "test": self.test_total - len(result['test'])
        }
        
        for split, n in need.items():
            pool = filler[filler["official_split"] == split]
            if n < 0:
                raise ValueError(f"{split}: {self.fixed.source} sudah {len(result[split])}, melebihi target total")
            if n > len(pool):
                raise ValueError(f"{split}: butuh {n} dari {self.filler.source}, tersedia {len(pool)}")
            result[split] += pool.sample(n=n, random_state=self.seed)["id"].tolist()
        
        all_ids = [i for ids in result.values() for i in ids]
        assert len(all_ids) == len(set(all_ids)), "ada id di lebih dari satu split"
        return result
    
    def save(self, split: dict, path) -> None:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} sudah ada, hapus dulu kalau memang mau dibuat ulang")
        info = {
            "seed": self.seed,
            "train_filler": self.train_filler,
            "val_total": self.val_total,
            "test_total": self.test_total,
            "split": split
        }
        path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    
    def export(self, split: dict, out_images, out_tables) -> None:
        assert not self.frame.empty, "panggil build() dulu"
        for dataset in (self.fixed, self.filler):
            lokasi = self.frame[self.frame["source"] == dataset.source].set_index("id")["location"]
            items = [(i, s, lokasi[i]) for s, ids in split.items() for i in ids if i in lokasi.index]
            dataset.export(items, out_images, out_tables)