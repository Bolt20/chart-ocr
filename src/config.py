"""Konfigurasi eksperimen. Hanya stdlib: aman diimpor di env Paddle, PyTorch, maupun evaluate."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    raw: str = "data/raw"                  # jalur relatif terhadap root repo
    images: str = "data/images"
    gt: str = "data/gt"
    split_file: str = "data/split.json"
    seed: int = 42                         # seed pemilihan PlotQA
    train_filler: int = 25000
    val_total: int = 10000
    test_total: int = 5000


@dataclass
class OCRConfig:
    variant: str|None = "small"
    device: str|None = "gpu"
    out: str = "outputs/{system}/ocr"


@dataclass
class TrainConfig:
    model: str|None = "Qwen/Qwen3-VL-4B-Instruct"
    quant: str|None = "4bit"
    precision: str|None = "fp16"           # T4 tidak mendukung bf16
    epochs: int|None = None
    lr: float|None = None
    batch_size: int|None = None
    grad_accum: int|None = None
    seed: int = 42                         # seed training, terpisah dari seed split

    # early stopping: dipantau dari eval_loss pada subset kecil val
    eval_steps: int|None = None
    eval_samples: int|None = None
    patience: int|None = None              # None = tanpa early stopping
    min_delta: float = 0.0
    save_total_limit: int = 3


@dataclass
class Experiment:
    name: str
    merge_level: int = 0                   # mulai dari 0 (tanpa merge)
    data: DataConfig = field(default_factory=DataConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=d["name"],
            merge_level=d.get("merge_level", 0),
            data=DataConfig(**d.get("data", {})),
            ocr=OCRConfig(**d.get("ocr", {})),
            train=TrainConfig(**d.get("train", {})),
        )

    def to_dict(self) -> dict:
        return asdict(self)                # ditulis ke results/<system>.json
