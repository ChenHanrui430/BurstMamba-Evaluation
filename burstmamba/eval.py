from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import ArrowBurstDataset, CachedBurstDataset, burst_collate_fn, export_burst_cache, fixed_burst_collate_fn
from .features import BurstFeatureConfig, SliceMode, feature_names_for_config
from .metrics import summarize_logits, summarize_open_world_logits
from .model import BurstMambaNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BurstMamba checkpoints.")
    parser.add_argument("--arrow", default="data/arrow/qnsm100/test.arrow")
    parser.add_argument("--checkpoint", default="data/checkpoints/burstmamba_qnsm100/best.pth")
    parser.add_argument("--config", default="data/checkpoints/burstmamba_qnsm100/config.json")
    parser.add_argument("--output", default="data/results/burstmamba_qnsm100_test.json")
    parser.add_argument("--prefix-seconds", type=float, default=None)
    parser.add_argument("--prefix-ratio", type=float, default=None)
    parser.add_argument("--prefix-unit", choices=["packets", "duration"], default="packets")
    parser.add_argument("--unknown-label", type=int, default=None)
    parser.add_argument("--cache-dir", default="data/cache/burstmamba/eval")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-in-memory", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--runtime-max-tokens", type=int, default=0)
    parser.add_argument("--pad-to-multiple", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_feature_config(config: dict[str, Any]) -> BurstFeatureConfig:
    raw = config.get("feature_config", {})
    if not isinstance(raw, dict):
        raw = {}
    return BurstFeatureConfig(
        max_time=float(raw.get("max_time", config.get("max_time", 60.0))),
        packet_size_scale=float(raw.get("packet_size_scale", config.get("packet_size_scale", 1500.0))),
        max_tokens=int(raw.get("max_tokens", config.get("max_tokens", 2048))),
        token_mode=str(raw.get("token_mode", config.get("token_mode", "burst"))),  # type: ignore[arg-type]
        window_packets=int(raw.get("window_packets", config.get("window_packets", 64))),
        window_stride=int(raw.get("window_stride", config.get("window_stride", 32))),
        use_effective_only=bool(raw.get("use_effective_only", not bool(config.get("include_ineffective", False)))),
        count_seq_len=int(raw.get("count_seq_len", config.get("count_seq_len", 25000))),
        count_cell_size=int(raw.get("count_cell_size", config.get("count_cell_size", 512))),
        count_max_cell=int(raw.get("count_max_cell", config.get("count_max_cell", 2))),
        count_time_threshold=float(raw.get("count_time_threshold", config.get("count_time_threshold", 0.1))),
        count_bin_width=float(raw.get("count_bin_width", config.get("count_bin_width", 0.0))),
        count_log_transform=bool(raw.get("count_log_transform", not bool(config.get("no_count_log_transform", False)))),
    )


def move_batch_to_device(x: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return x[0].to(device, non_blocking=True), x[1].to(device, non_blocking=True)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device(args.device)
    feature_config = load_feature_config(config)
    slice_mode: SliceMode = "full"
    slice_value: float | None = None
    if args.prefix_seconds is not None and args.prefix_ratio is not None:
        raise ValueError("Use only one of --prefix-seconds or --prefix-ratio")
    if args.prefix_seconds is not None:
        slice_mode = "time"
        slice_value = args.prefix_seconds
    elif args.prefix_ratio is not None:
        slice_mode = "duration_ratio" if args.prefix_unit == "duration" else "ratio"
        slice_value = args.prefix_ratio

    if args.no_cache or slice_mode != "full":
        dataset = ArrowBurstDataset(args.arrow, feature_config, slice_mode=slice_mode, slice_value=slice_value)
        collate_fn = burst_collate_fn
    else:
        cache_name = f"{Path(args.arrow).stem}_{feature_config.token_mode}_t{int(feature_config.max_time)}_mt{feature_config.max_tokens}_"
        if feature_config.token_mode == "countmamba":
            cache_name += (
                f"seq{feature_config.count_seq_len}_cmc{feature_config.count_max_cell}_"
                f"cs{feature_config.count_cell_size}_ct{feature_config.count_time_threshold:g}_"
                f"cbw{getattr(feature_config, 'count_bin_width', 0.0):g}_clog{int(feature_config.count_log_transform)}_"
            )
        else:
            cache_name += f"wp{feature_config.window_packets}_ws{feature_config.window_stride}_"
        cache_name += f"eff{int(feature_config.use_effective_only)}"
        cache_dir = Path(args.cache_dir) / cache_name
        export_burst_cache(
            args.arrow,
            cache_dir,
            feature_config,
            rebuild=args.rebuild_cache,
            num_workers=args.num_workers,
            batch_size=max(args.batch_size, 128),
        )
        dataset = CachedBurstDataset(cache_dir, in_memory=args.cache_in_memory, max_length=args.runtime_max_tokens)
        collate_fn = functools.partial(fixed_burst_collate_fn, pad_to_multiple=args.pad_to_multiple)
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_fn,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = max(int(args.prefetch_factor), 1)
    loader = DataLoader(dataset, **loader_kwargs)
    model = BurstMambaNet(
        num_classes=int(config["num_classes"]),
        in_features=len(config.get("feature_names", feature_names_for_config(feature_config))),
        embed_dim=int(config.get("embed_dim", 192)),
        depth=int(config.get("depth", 6)),
        architecture=str(config.get("architecture", "flat")),
        chunk_size=int(config.get("chunk_size", 64)),
        local_depth=int(config.get("local_depth", 0)),
        global_depth=int(config.get("global_depth", 0)),
        mlp_ratio=float(config.get("mlp_ratio", 2.0)),
        dropout=float(config.get("dropout", 0.2)),
        drop_path_rate=float(config.get("drop_path_rate", 0.15)),
        mixer_type=str(config.get("effective_mixer", config.get("mixer_type", "auto"))),
        mamba_d_state=int(config.get('mamba_d_state', 128)),
        mamba_chunk_size=int(config.get('mamba_chunk_size', 64)),
        mamba_is_mimo=bool(config.get('mamba_is_mimo', False)),
        mamba_mimo_rank=int(config.get('mamba_mimo_rank', 4)),
        mamba_headdim=int(config.get('mamba_headdim', 0)),
        mamba_outproj_norm=bool(config.get("mamba_outproj_norm", False)),
        input_stem=str(config.get("input_stem", "linear")),
        stem_conv_causal=str(config.get("stem_conv_mode", "same")) == "causal",
        stem_kernels=tuple(int(item) for item in config.get("stem_kernels", [3, 7, 15])),
        stem_depth=int(config.get("stem_depth", 2)),
        stem_stride=int(config.get("stem_stride", 1)),
        pool_last=bool(config.get("pool_last", True)),
        pool_summary=str(config.get("pool_summary", "full")),
        pool_heads=int(config.get("pool_heads", 1)),
        channel_mixer=str(config.get("channel_mixer", "glu")),
        block_norm=str(config.get("block_norm", "layernorm")),
        final_norm=str(config.get("final_norm", "layernorm")),
        stem_output_norm=str(config.get("stem_output_norm", "layernorm")),
        pool_score_norm=str(config.get("pool_score_norm", "layernorm")),
        pool_score_type=str(config.get("pool_score_type", "tanh")),
        head_input_norm=str(config.get("head_input_norm", "layernorm")),
        head_embed_dim=int(config.get("head_embed_dim", 0)),
        head_activation=str(config.get("head_activation", "gelu")),
        chunk_context_weight=float(config.get("chunk_context_weight", 0.0)),
        chunk_context_size=int(config.get("chunk_context_size", 64)),
        chunk_context_init_logit=float(config.get("chunk_context_init_logit", -4.0)),
        cosine_scale=float(config.get("cosine_scale", 32.0)),
        margin=float(config.get("cosine_margin", 0.15)),
        margin_type=str(config.get("margin_type", "cosface")),
        local_attn_window=int(config.get("local_attn_window", 0)),
        local_attn_heads=int(config.get("local_attn_heads", 4)),
        local_attn_every=int(config.get("local_attn_every", 2)),
        local_attn_causal=bool(config.get("local_attn_causal", True)),
        local_conv_causal=str(config.get("local_conv_mode", "causal")) == "causal",
        local_evidence_mode=str(config.get("local_evidence_mode", "all")),
        bidirectional_mamba=bool(config.get("bidirectional_mamba", False)),
        class_centers=int(config.get("class_centers", 1)),
        unknown_label=int(config.get("unknown_label", -1)),
        unknown_class_centers=int(config.get("unknown_class_centers", 1)),
        unknown_logit_tau=float(config.get("unknown_logit_tau", 0.07)),
        adapter_dim=int(config.get("adapter_dim", 0)),
        auxiliary_heads=bool(config.get("auxiliary_heads", False)),
        chunk_auxiliary=bool(config.get("chunk_auxiliary", False)),
        chunk_aux_size=int(config.get("chunk_aux_size", 64)),
        aux_logit_fusion_weight=float(config.get("aux_logit_fusion_weight", 0.0)),
        dual_head=bool(config.get("dual_head", False)),
        dual_head_fusion_weight=float(config.get("dual_head_fusion_weight", 0.0)),
        chunk_logit_fusion_weight=float(config.get("chunk_logit_fusion_weight", 0.0)),
        chunk_logit_fusion_topk=int(config.get("chunk_logit_fusion_topk", 3)),
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for x, y in tqdm(loader, desc="Evaluate", unit="batch"):
        logits = model(move_batch_to_device(x, device))
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(y.numpy())
    labels_np = np.concatenate(labels_all)
    logits_np = np.concatenate(logits_all)
    result = summarize_logits(labels_np, logits_np)
    unknown_label = args.unknown_label
    if unknown_label is not None:
        result.update(summarize_open_world_logits(labels_np, logits_np, unknown_label=int(unknown_label)))
    result["num_samples"] = len(dataset)
    result["slice_mode"] = slice_mode
    result["slice_value"] = slice_value
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
