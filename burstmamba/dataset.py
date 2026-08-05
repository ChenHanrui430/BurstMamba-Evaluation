from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .features import BurstFeatureConfig, SliceMode, build_burst_tokens, feature_names_for_config


class ArrowBurstDataset(Dataset):
    def __init__(
        self,
        arrow_path: str | Path,
        config: BurstFeatureConfig,
        slice_mode: SliceMode = "full",
        slice_value: float | None = None,
        random_prefix_min_ratio: float = 1.0,
        random_prefix_prob: float = 0.0,
    ):
        self.arrow_path = Path(arrow_path)
        self.config = config
        self.slice_mode = slice_mode
        self.slice_value = slice_value
        self.random_prefix_min_ratio = float(random_prefix_min_ratio)
        self.random_prefix_prob = float(random_prefix_prob)
        self._source: pa.MemoryMappedFile | None = None
        self._reader: ipc.RecordBatchFileReader | None = None
        self._table: pa.Table | None = None
        self._columns: dict[str, pa.ChunkedArray] | None = None
        self._open()
        table = cast(pa.Table, self._table)
        self.length = int(table.num_rows)
        if self.length == 0:
            raise ValueError(f"No rows found in {self.arrow_path}")

    def _open(self) -> None:
        if self._reader is not None:
            return
        self._source = pa.memory_map(str(self.arrow_path), "r")
        self._reader = ipc.open_file(self._source)
        table = self._reader.read_all().select(["timestamps", "signed_sizes", "payload_sizes", "is_effective", "label"])
        self._table = table
        self._columns = {name: table.column(name) for name in table.column_names}

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_source"] = None
        state["_reader"] = None
        state["_table"] = None
        state["_columns"] = None
        return state

    def __len__(self) -> int:
        return self.length

    def _runtime_slice(self) -> tuple[SliceMode, float | None]:
        if self.random_prefix_prob <= 0.0 or self.random_prefix_min_ratio >= 1.0:
            return self.slice_mode, self.slice_value
        if np.random.random() >= self.random_prefix_prob:
            return self.slice_mode, self.slice_value
        ratio = float(np.random.uniform(max(self.random_prefix_min_ratio, 1e-3), 1.0))
        return "ratio", ratio

    def __getitem__(self, index: int) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        self._open()
        columns = cast(dict[str, pa.ChunkedArray], self._columns)
        timestamps = np.asarray(columns["timestamps"][index].as_py(), dtype=np.float32)
        signed_sizes = np.asarray(columns["signed_sizes"][index].as_py(), dtype=np.float32)
        payload_sizes = np.asarray(columns["payload_sizes"][index].as_py(), dtype=np.float32)
        is_effective = np.asarray(columns["is_effective"][index].as_py(), dtype=bool)
        slice_mode, slice_value = self._runtime_slice()
        tokens, length = build_burst_tokens(
            timestamps,
            signed_sizes,
            payload_sizes,
            is_effective,
            self.config,
            slice_mode=slice_mode,
            slice_value=slice_value,
        )
        label = int(columns["label"][index].as_py())
        return (torch.from_numpy(tokens), torch.tensor(length, dtype=torch.long)), torch.tensor(label, dtype=torch.long)


def burst_collate_fn(
    batch: list[tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]]
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    features: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    max_len = 1
    for (x, length), label in batch:
        features.append(x)
        lengths.append(length)
        labels.append(label)
        max_len = max(max_len, int(x.shape[0]))
    padded = [F.pad(x, (0, 0, 0, max_len - int(x.shape[0]))) for x in features]
    return (torch.stack(padded, dim=0), torch.stack(lengths, dim=0)), torch.stack(labels, dim=0)


def fixed_burst_collate_fn(
    batch: list[tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]],
    pad_to_multiple: int = 64,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    features: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    max_len = 1
    for (x, length), label in batch:
        length_value = int(length.item())
        max_len = max(max_len, min(max(length_value, 1), int(x.shape[0])))
        lengths.append(length)
        labels.append(label)
        features.append(x)
    if pad_to_multiple > 1:
        max_len = ((max_len + int(pad_to_multiple) - 1) // int(pad_to_multiple)) * int(pad_to_multiple)
        max_len = min(max_len, int(features[0].shape[0]))
    trimmed = [x[:max_len] for x in features]
    return (torch.stack(trimmed, dim=0), torch.stack(lengths, dim=0)), torch.stack(labels, dim=0)


def _cache_metadata(config: BurstFeatureConfig, arrow_path: str | Path) -> dict[str, object]:
    feature_names = feature_names_for_config(config)
    return {
        "input_arrow": str(Path(arrow_path).resolve()),
        "feature_config": config.to_dict(),
        "feature_names": list(feature_names),
        "feature_dim": len(feature_names),
    }


def _metadata_matches(actual: dict[str, object], expected: dict[str, object]) -> bool:
    for key, value in expected.items():
        if actual.get(key) != value:
            return False
    return True


def export_burst_cache(
    arrow_path: str | Path,
    output_dir: str | Path,
    config: BurstFeatureConfig,
    rebuild: bool = False,
    num_workers: int = 0,
    batch_size: int = 128,
) -> dict[str, object]:
    output_path = Path(output_dir)
    features_path = output_path / "features.npy"
    lengths_path = output_path / "lengths.npy"
    labels_path = output_path / "labels.npy"
    metadata_path = output_path / "metadata.json"
    expected = _cache_metadata(config, arrow_path)
    if not rebuild and features_path.exists() and lengths_path.exists() and labels_path.exists() and metadata_path.exists():
        metadata = cast(dict[str, object], json.loads(metadata_path.read_text(encoding="utf-8")))
        if _metadata_matches(metadata, expected):
            return metadata

    source = ArrowBurstDataset(arrow_path, config)
    feature_names = feature_names_for_config(config)
    output_path.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    tmp_features_path = tmp_path / "features.npy"
    tmp_lengths_path = tmp_path / "lengths.npy"
    tmp_labels_path = tmp_path / "labels.npy"

    features = np.lib.format.open_memmap(
        tmp_features_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(source), int(config.max_tokens), len(feature_names)),
    )
    lengths = np.lib.format.open_memmap(tmp_lengths_path, mode="w+", dtype=np.int32, shape=(len(source),))
    labels = np.lib.format.open_memmap(tmp_labels_path, mode="w+", dtype=np.int64, shape=(len(source),))

    loader_kwargs: dict[str, object] = {
        "batch_size": max(int(batch_size), 1),
        "shuffle": False,
        "drop_last": False,
        "num_workers": max(int(num_workers), 0),
        "collate_fn": burst_collate_fn,
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(source, **loader_kwargs)
    offset = 0
    for (batch_tokens, batch_lengths), batch_labels in tqdm(loader, desc=f"Build burst cache {Path(arrow_path).name}", unit="batch"):
        batch_size_actual = int(batch_labels.shape[0])
        write_tokens = batch_tokens.numpy()
        write_lengths = batch_lengths.numpy().astype(np.int32, copy=False)
        write_labels = batch_labels.numpy().astype(np.int64, copy=False)
        end = offset + batch_size_actual
        copy_len = min(write_tokens.shape[1], int(config.max_tokens))
        if copy_len > 0:
            features[offset:end, :copy_len] = write_tokens[:, :copy_len]
        lengths[offset:end] = np.minimum(np.maximum(write_lengths, 0), int(config.max_tokens))
        labels[offset:end] = write_labels
        offset = end

    features.flush()
    lengths.flush()
    labels.flush()
    del features
    del lengths
    del labels
    metadata = {
        **expected,
        "num_samples": len(source),
        "feature_shape": [len(source), int(config.max_tokens), len(feature_names)],
    }

    (tmp_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    backup_path = output_path.with_name(f".{output_path.name}.bak")
    if backup_path.exists():
        shutil.rmtree(backup_path)
    if output_path.exists():
        try:
            output_path.rename(backup_path)
        except OSError:
            shutil.move(str(output_path), str(backup_path))
    try:
        tmp_path.rename(output_path)
    except OSError:
        shutil.move(str(tmp_path), str(output_path))
    if backup_path.exists():
        shutil.rmtree(backup_path)
    return metadata


class CachedBurstDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        random_prefix_min_ratio: float = 1.0,
        random_prefix_prob: float = 0.0,
        in_memory: bool = False,
        max_length: int | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        mmap_mode = None if in_memory else "c"
        self.features = np.load(self.cache_dir / "features.npy", mmap_mode=mmap_mode)
        self.lengths = np.load(self.cache_dir / "lengths.npy", mmap_mode=mmap_mode)
        self.labels = np.load(self.cache_dir / "labels.npy", mmap_mode=mmap_mode)
        self.random_prefix_min_ratio = float(random_prefix_min_ratio)
        self.random_prefix_prob = float(random_prefix_prob)
        self.max_length = None if max_length is None or int(max_length) <= 0 else int(max_length)
        if self.features.ndim != 3:
            raise ValueError(f"Expected cached features to be 3D, got shape {self.features.shape}")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        length = int(self.lengths[index])
        if self.max_length is not None:
            length = min(length, self.max_length)
        if self.random_prefix_prob > 0.0 and self.random_prefix_min_ratio < 1.0 and np.random.random() < self.random_prefix_prob:
            ratio = float(np.random.uniform(max(self.random_prefix_min_ratio, 1e-3), 1.0))
            length = max(1, int(np.ceil(length * ratio)))
        feature = torch.from_numpy(self.features[index])
        return (feature, torch.tensor(length, dtype=torch.long)), torch.tensor(int(self.labels[index]), dtype=torch.long)


def infer_num_classes(arrow_path: str | Path) -> int:
    with Path(arrow_path).open("rb") as source:
        table = ipc.open_file(source).read_all()
    labels = table.column("label").to_pylist()
    return len(set(int(label) for label in labels))
