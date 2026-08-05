from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np


TokenMode = Literal["burst", "packet_window", "countmamba"]
SliceMode = Literal["full", "time", "ratio", "duration_ratio"]


TOKEN_FEATURE_NAMES = (
    "signed_count_balance",
    "total_packet_count",
    "out_payload_sum",
    "in_payload_sum",
    "signed_payload_balance",
    "duration_log_ms",
    "gap_log_ms",
    "mean_log_iat",
    "std_log_iat",
    "max_log_iat",
    "transition_count",
    "direction_balance",
    "start_time_fraction",
    "end_time_fraction",
)


@dataclass(frozen=True)
class BurstFeatureConfig:
    max_time: float = 60.0
    packet_size_scale: float = 1500.0
    max_tokens: int = 2048
    token_mode: TokenMode = "burst"
    window_packets: int = 64
    window_stride: int = 32
    use_effective_only: bool = True
    count_seq_len: int = 25000
    count_cell_size: int = 512
    count_max_cell: int = 2
    count_time_threshold: float = 0.1
    count_bin_width: float = 0.0
    count_log_transform: bool = True

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return asdict(self)


def countmamba_feature_names(max_cell: int = 2) -> tuple[str, ...]:
    names: list[str] = []
    for cell in range(max(int(max_cell), 0) + 1):
        names.extend((f"cell_{cell}_in_count", f"cell_{cell}_out_count"))
    names.extend(("time_bin_gap", "cluster_count"))
    return tuple(names)


def feature_names_for_config(config: BurstFeatureConfig) -> tuple[str, ...]:
    if config.token_mode == "countmamba":
        return countmamba_feature_names(config.count_max_cell)
    return TOKEN_FEATURE_NAMES


def slice_trace(
    timestamps: np.ndarray,
    signed_sizes: np.ndarray,
    payload_sizes: np.ndarray,
    is_effective: np.ndarray | None,
    config: BurstFeatureConfig,
    mode: SliceMode = "full",
    value: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = timestamps.astype(np.float32, copy=False)
    signed_sizes = signed_sizes.astype(np.float32, copy=False)
    payload_sizes = payload_sizes.astype(np.float32, copy=False)
    if is_effective is not None and config.use_effective_only:
        effective_mask = is_effective.astype(bool, copy=False)
        timestamps = timestamps[effective_mask]
        signed_sizes = signed_sizes[effective_mask]
        payload_sizes = payload_sizes[effective_mask]

    valid = (timestamps >= 0.0) & (timestamps <= float(config.max_time)) & (signed_sizes != 0.0)
    timestamps = timestamps[valid]
    signed_sizes = signed_sizes[valid]
    payload_sizes = payload_sizes[valid]

    if mode == "full":
        return timestamps, signed_sizes, payload_sizes
    if value is None:
        raise ValueError(f"slice value is required for slice_mode={mode!r}")
    if mode == "time":
        mask = timestamps <= max(float(value), 0.0)
        return timestamps[mask], signed_sizes[mask], payload_sizes[mask]
    if mode == "ratio":
        ratio = float(value)
        if not 0.0 < ratio <= 1.0:
            raise ValueError("ratio slice value must be in (0, 1]")
        if timestamps.size == 0:
            return timestamps, signed_sizes, payload_sizes
        cutoff = int(np.ceil(timestamps.size * ratio))
        return timestamps[:cutoff], signed_sizes[:cutoff], payload_sizes[:cutoff]
    if mode == "duration_ratio":
        ratio = float(value)
        if not 0.0 < ratio <= 1.0:
            raise ValueError("duration_ratio slice value must be in (0, 1]")
        if timestamps.size == 0:
            return timestamps, signed_sizes, payload_sizes
        cutoff_time = float(timestamps[-1]) * ratio
        cutoff = int(np.searchsorted(timestamps, cutoff_time, side="right"))
        return timestamps[:cutoff], signed_sizes[:cutoff], payload_sizes[:cutoff]
    raise ValueError(f"Unsupported slice_mode: {mode!r}")


def _signed_log1p(value: float | np.ndarray) -> float | np.ndarray:
    return np.sign(value) * np.log1p(np.abs(value))


def _log_ms(seconds: float | np.ndarray) -> float | np.ndarray:
    return np.log1p(np.maximum(seconds, 0.0) * 1000.0)


def _packet_iat_features(ts: np.ndarray) -> tuple[float, float, float]:
    if ts.size <= 1:
        return 0.0, 0.0, 0.0
    iat = np.diff(ts, prepend=ts[0])
    iat[0] = 0.0
    log_iat = _log_ms(iat).astype(np.float32, copy=False)
    return float(log_iat.mean()), float(log_iat.std()), float(log_iat.max())


def _token_from_packet_span(
    ts: np.ndarray,
    signed: np.ndarray,
    payload: np.ndarray,
    prev_end_time: float,
    max_time: float,
    packet_size_scale: float,
) -> np.ndarray:
    direction = np.sign(signed).astype(np.int8, copy=False)
    out_mask = direction > 0
    in_mask = direction < 0
    payload_raw = np.maximum(payload, np.abs(signed)).astype(np.float32, copy=False)
    out_count = float(out_mask.sum())
    in_count = float(in_mask.sum())
    total_count = out_count + in_count
    out_payload = float(payload_raw[out_mask].sum()) / max(packet_size_scale, 1e-6)
    in_payload = float(payload_raw[in_mask].sum()) / max(packet_size_scale, 1e-6)
    start = float(ts[0])
    end = float(ts[-1])
    duration = max(end - start, 0.0)
    gap = max(start - prev_end_time, 0.0)
    mean_iat, std_iat, max_iat = _packet_iat_features(ts)
    transitions = float(np.count_nonzero(direction[1:] != direction[:-1])) if direction.size > 1 else 0.0
    balance = (out_count - in_count) / max(total_count, 1.0)
    return np.asarray(
        [
            _signed_log1p(out_count - in_count),
            np.log1p(total_count),
            np.log1p(out_payload),
            np.log1p(in_payload),
            _signed_log1p(out_payload - in_payload),
            _log_ms(duration),
            _log_ms(gap),
            mean_iat,
            std_iat,
            max_iat,
            np.log1p(transitions),
            balance,
            np.clip(start / max(max_time, 1e-6), 0.0, 1.0),
            np.clip(end / max(max_time, 1e-6), 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def _burst_spans(signed_sizes: np.ndarray) -> list[tuple[int, int]]:
    if signed_sizes.size == 0:
        return []
    direction = np.sign(signed_sizes).astype(np.int8, copy=False)
    starts = [0]
    changes = np.nonzero(direction[1:] != direction[:-1])[0] + 1
    starts.extend(int(index) for index in changes.tolist())
    starts.append(int(direction.size))
    return [(starts[i], starts[i + 1]) for i in range(len(starts) - 1) if starts[i + 1] > starts[i]]


def _packet_window_spans(num_packets: int, window_packets: int, stride: int) -> list[tuple[int, int]]:
    if num_packets <= 0:
        return []
    window = max(int(window_packets), 1)
    stride = max(int(stride), 1)
    spans: list[tuple[int, int]] = []
    for start in range(0, num_packets, stride):
        end = min(start + window, num_packets)
        if end > start:
            spans.append((start, end))
        if end == num_packets:
            break
    return spans


def _downsample_tokens(tokens: np.ndarray, max_tokens: int) -> np.ndarray:
    if tokens.shape[0] <= max_tokens:
        return tokens
    # Contiguous mean pooling keeps chronology and avoids throwing away the tail.
    boundaries = np.linspace(0, tokens.shape[0], num=max_tokens + 1, dtype=np.int64)
    pooled = np.zeros((max_tokens, tokens.shape[1]), dtype=np.float32)
    for index in range(max_tokens):
        start = int(boundaries[index])
        end = max(int(boundaries[index + 1]), start + 1)
        pooled[index] = tokens[start:end].mean(axis=0)
    return pooled


def _build_countmamba_tokens(
    ts: np.ndarray,
    signed: np.ndarray,
    config: BurstFeatureConfig,
) -> tuple[np.ndarray, int]:
    max_tokens = max(int(config.max_tokens), 1)
    max_cell = max(int(config.count_max_cell), 0)
    cell_size = max(float(config.count_cell_size), 1.0)
    seq_len = max(int(config.count_seq_len), 0)
    if seq_len > 0 and signed.size > seq_len:
        ts = ts[:seq_len]
        signed = signed[:seq_len]

    feature_dim = len(countmamba_feature_names(max_cell))
    tokens = np.zeros((max_tokens, feature_dim), dtype=np.float32)
    if ts.size == 0:
        return tokens, 0

    bin_width = float(config.count_bin_width) if float(config.count_bin_width) > 0.0 else float(config.max_time) / float(max_tokens)
    if bin_width <= 0.0:
        raise ValueError("count bin width must be positive for countmamba token mode")
    time_interval = bin_width * float(config.count_time_threshold)

    current_index = 0
    current_timestamps: list[float] = []
    last_index = 0
    for signed_value, timestamp in zip(signed, ts):
        direction = int(np.sign(signed_value))
        if direction == 0:
            continue
        cell = min(int(abs(float(signed_value)) // cell_size), max_cell)
        fragment = 0 if direction < 0 else 1
        channel = 2 * cell + fragment
        index = min(math.floor(float(timestamp) / bin_width), max_tokens - 1)
        index = max(index, 0)
        tokens[index, channel] += 1.0
        last_index = max(last_index, index)

        if index != current_index:
            tokens[index, 2 * max_cell + 2] = max(index - current_index, 0)
            if current_timestamps:
                delta_t = np.diff(np.asarray(current_timestamps, dtype=np.float32))
                cluster_count = int(np.sum(delta_t > time_interval) + 1)
            else:
                cluster_count = 0
            tokens[current_index, 2 * max_cell + 3] = float(cluster_count)
            current_index = index
            current_timestamps = [float(timestamp)]
        else:
            current_timestamps.append(float(timestamp))

    if current_timestamps:
        delta_t = np.diff(np.asarray(current_timestamps, dtype=np.float32))
        cluster_count = int(np.sum(delta_t > time_interval) + 1)
        tokens[current_index, 2 * max_cell + 3] = float(cluster_count)

    if config.count_log_transform:
        tokens = np.log1p(tokens, dtype=np.float32)
    return tokens.astype(np.float32, copy=False), int(last_index + 1)


def _build_burst_tokens_vectorized(
    ts: np.ndarray,
    signed: np.ndarray,
    payload: np.ndarray,
    config: BurstFeatureConfig,
) -> np.ndarray:
    direction = np.sign(signed).astype(np.int8, copy=False)
    if direction.size == 0:
        return np.zeros((0, len(TOKEN_FEATURE_NAMES)), dtype=np.float32)
    starts = np.r_[0, np.nonzero(direction[1:] != direction[:-1])[0] + 1].astype(np.int64, copy=False)
    ends = np.r_[starts[1:], direction.size].astype(np.int64, copy=False)
    token_count = int(starts.size)
    lengths = (ends - starts).astype(np.float32, copy=False)
    signs = direction[starts].astype(np.float32, copy=False)
    payload_raw = np.maximum(payload, np.abs(signed)).astype(np.float32, copy=False)
    payload_sum = np.add.reduceat(payload_raw, starts) / max(float(config.packet_size_scale), 1e-6)
    out_payload = np.where(signs > 0.0, payload_sum, 0.0)
    in_payload = np.where(signs < 0.0, payload_sum, 0.0)
    start_times = ts[starts].astype(np.float32, copy=False)
    end_times = ts[ends - 1].astype(np.float32, copy=False)
    durations = np.maximum(end_times - start_times, 0.0)
    prev_end_times = np.r_[0.0, end_times[:-1]].astype(np.float32, copy=False)
    gaps = np.maximum(start_times - prev_end_times, 0.0)

    iat = np.diff(ts, prepend=ts[0]).astype(np.float32, copy=False)
    iat[starts] = 0.0
    log_iat = _log_ms(iat).astype(np.float32, copy=False)
    iat_sum = np.add.reduceat(log_iat, starts)
    iat_square_sum = np.add.reduceat(np.square(log_iat), starts)
    iat_mean = iat_sum / np.maximum(lengths, 1.0)
    iat_second = iat_square_sum / np.maximum(lengths, 1.0)
    iat_std = np.sqrt(np.maximum(iat_second - np.square(iat_mean), 0.0)).astype(np.float32, copy=False)
    iat_max = np.maximum.reduceat(log_iat, starts)

    tokens = np.zeros((token_count, len(TOKEN_FEATURE_NAMES)), dtype=np.float32)
    tokens[:, 0] = _signed_log1p(signs * lengths)
    tokens[:, 1] = np.log1p(lengths)
    tokens[:, 2] = np.log1p(out_payload)
    tokens[:, 3] = np.log1p(in_payload)
    tokens[:, 4] = _signed_log1p(out_payload - in_payload)
    tokens[:, 5] = _log_ms(durations)
    tokens[:, 6] = _log_ms(gaps)
    tokens[:, 7] = iat_mean
    tokens[:, 8] = iat_std
    tokens[:, 9] = iat_max
    tokens[:, 10] = 0.0
    tokens[:, 11] = signs
    tokens[:, 12] = np.clip(start_times / max(float(config.max_time), 1e-6), 0.0, 1.0)
    tokens[:, 13] = np.clip(end_times / max(float(config.max_time), 1e-6), 0.0, 1.0)
    return tokens


def build_burst_tokens(
    timestamps: np.ndarray,
    signed_sizes: np.ndarray,
    payload_sizes: np.ndarray,
    is_effective: np.ndarray | None,
    config: BurstFeatureConfig,
    slice_mode: SliceMode = "full",
    slice_value: float | None = None,
) -> tuple[np.ndarray, int]:
    ts, signed, payload = slice_trace(timestamps, signed_sizes, payload_sizes, is_effective, config, slice_mode, slice_value)
    if ts.size == 0:
        return np.zeros((1, len(feature_names_for_config(config))), dtype=np.float32), 0

    if config.token_mode == "countmamba":
        return _build_countmamba_tokens(ts, signed, config)
    if config.token_mode == "burst":
        tokens = _build_burst_tokens_vectorized(ts, signed, payload, config)
        tokens = _downsample_tokens(tokens, max(int(config.max_tokens), 1))
        return tokens.astype(np.float32, copy=False), int(tokens.shape[0])
    elif config.token_mode == "packet_window":
        spans = _packet_window_spans(ts.size, config.window_packets, config.window_stride)
    else:
        raise ValueError(f"Unsupported token_mode: {config.token_mode!r}")

    tokens = np.zeros((len(spans), len(TOKEN_FEATURE_NAMES)), dtype=np.float32)
    prev_end_time = 0.0
    for token_index, (start, end) in enumerate(spans):
        tokens[token_index] = _token_from_packet_span(
            ts[start:end],
            signed[start:end],
            payload[start:end],
            prev_end_time,
            config.max_time,
            config.packet_size_scale,
        )
        prev_end_time = float(ts[end - 1])

    tokens = _downsample_tokens(tokens, max(int(config.max_tokens), 1))
    return tokens.astype(np.float32, copy=False), int(tokens.shape[0])
