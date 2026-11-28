"""Pinned English/MENA data and the shared sample order."""
import math
import random
from pathlib import Path
from zipfile import ZipFile

DATASET_ID = "QCRI/MMCQA-SemEval27"
DATASET_REVISION = "41c0b5b285778c1bbefceb14bacae683fcacfe9b"
SEED = 42
TRACK = "en"
SPLIT_SIZE = 1000
MAX_PIXELS = 512 * 28 * 28
STAGES = {"smoke": ("dev", 20), "screening": ("dev", 200),
          "full-dev": ("dev", SPLIT_SIZE), "devtest": ("devtest", SPLIT_SIZE)}
PROMPT = "Answer the question about the image in one or two sentences, in English. Give only the answer."
MAX_NEW_TOKENS = 64


def prepare_split(root: Path, split: str) -> Path:
    from huggingface_hub import hf_hub_download

    if split not in {"dev", "devtest"}:
        raise ValueError(f"Unknown split {split}")
    root.mkdir(parents=True, exist_ok=True)
    parquet = root / f"qa/mena/{split}_en.parquet"
    options = dict(repo_id=DATASET_ID, revision=DATASET_REVISION,
                   repo_type="dataset", local_dir=root)
    hf_hub_download(filename=parquet.relative_to(root).as_posix(), **options)
    rows = read_rows(parquet, split, root, check_media=False)
    expected = {row["image"] for row in rows}
    if any(not (root / path).is_file() for path in expected):
        archive = hf_hub_download(filename=f"archives/images_mena_{split}.zip", **options)
        with ZipFile(archive) as images:
            names = set(images.namelist())
            for path in sorted(expected):
                target = root / path
                if target.is_file():
                    continue
                if path not in names:
                    raise ValueError(f"{archive} lacks required member {path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".part")
                temporary.write_bytes(images.read(path))
                temporary.replace(target)
    return parquet


def read_rows(parquet: Path, split: str, root: Path, *, check_media=True) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    required = {"id", "image", "question"}
    if split == "dev" and "answer" not in table.column_names:
        raise ValueError("Dev parquet must contain gold answers")
    if len(table) != SPLIT_SIZE or not required.issubset(table.column_names):
        raise ValueError(f"{parquet} must contain {SPLIT_SIZE} official QA rows")
    if split == "dev":
        if any(not isinstance(a, str) or not a.strip() for a in table["answer"].to_pylist()):
            raise ValueError("Dev parquet contains empty references")
    rows = table.select(["id", "image", "question"]).to_pylist()
    ids = set()
    for row in rows:
        if any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise ValueError(f"Invalid QA row in {parquet}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate sample ID {row['id']}")
        ids.add(row["id"])
        path = Path(row["image"])
        if len(path.parts) != 2 or path.parts[0] != "images" or path.name in {"..", "."}:
            raise ValueError(f"Unexpected media path {path}")
        if check_media and not (root / path).is_file():
            raise FileNotFoundError(root / path)
    return rows


def select_samples(rows: list[dict], stage: str) -> list[dict]:
    split, size = STAGES[stage]
    if split == "devtest":
        return rows[:size]
    ordered = sorted(rows, key=lambda row: row["id"])
    random.Random(SEED).shuffle(ordered)
    return ordered[:size]


def load_image(path: Path):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.width * image.height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (image.width * image.height))
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image
