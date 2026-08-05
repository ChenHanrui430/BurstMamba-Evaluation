from __future__ import annotations

import marshal
import types
from pathlib import Path

_BASE_PYC = Path(__file__).with_name("model_base.cpython-312.pyc")
with _BASE_PYC.open("rb") as _fh:
    _fh.read(16)
    _code = marshal.load(_fh)
exec(_code, globals())

_BaseBurstMambaNet = BurstMambaNet
_ORIGINAL_SELECT_MAMBA_FACTORY = select_mamba_factory


def _patch_tvm_ffi_for_tilelang_py312() -> None:
    try:
        import tvm_ffi.registry as _registry
    except Exception:
        return
    if not getattr(_registry, "_earlyvsf_skip_dunder_fields", False):
        def _safe_add_class_attrs(type_cls: type, type_info):
            for field in type_info.fields:
                name = field.name
                if name in {"__dict__", "__weakref__"}:
                    continue
                if name not in type_cls.__dict__:
                    try:
                        setattr(type_cls, name, field.as_property(type_cls))
                    except AttributeError:
                        if name.startswith("__") and name.endswith("__"):
                            continue
                        raise
            has_ffi_init = False
            for method in type_info.methods:
                name = method.name
                if name == "__ffi_init__":
                    _registry._install_ffi_init_attr(type_cls, type_info, method.func)
                    has_ffi_init = True
                    continue
                if not hasattr(type_cls, name):
                    setattr(type_cls, name, method.as_callable(type_cls))
            if not has_ffi_init:
                ffi_init = _registry.core._lookup_type_attr(type_info.type_index, "__ffi_init__")
                if ffi_init is not None:
                    _registry._install_ffi_init_attr(type_cls, type_info, ffi_init)
            return type_cls

        _registry._add_class_attrs = _safe_add_class_attrs
        _registry._earlyvsf_skip_dunder_fields = True

    try:
        import tvm.runtime.support as _support
    except Exception:
        return
    if getattr(_support, "_earlyvsf_safe_derived_object", False):
        return

    _orig_derived_object = _support.derived_object

    def _safe_derived_object(cls):
        decorated = _orig_derived_object(cls)
        orig_setattr = decorated.__setattr__

        def __setattr__(self, name, value):
            if name in {"_inst", "key", "handle"} or "_inst" not in self.__dict__:
                object.__setattr__(self, name, value)
                return
            orig_setattr(self, name, value)

        decorated.__setattr__ = __setattr__
        return decorated

    _support.derived_object = _safe_derived_object
    _support._earlyvsf_safe_derived_object = True


def _ensure_mamba3_mimo_kernel() -> None:
    _patch_tvm_ffi_for_tilelang_py312()
    try:
        from mamba_ssm.modules import mamba3 as _mamba3_module
    except Exception as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "Mamba3 MIMO requested, but mamba_ssm.modules.mamba3 cannot be imported. "
            "TileLang/tvm_ffi is often the failing dependency on Python 3.12."
        ) from exc
    if getattr(_mamba3_module, "mamba3_mimo_combined", None) is None:
        raise RuntimeError(
            "Mamba3 MIMO requested, but the TileLang MIMO kernel is not importable. "
            "Install TileLang in this environment, for example: uv pip install tilelang==0.1.8"
        )


def _make_mimo_rank_select_factory(mimo_rank: int):
    def _select_mamba_factory(
        mixer_type: str,
        d_state: int = 128,
        chunk_size: int = 64,
        is_mimo: bool = False,
        headdim: int = 0,
        outproj_norm: bool = False,
    ):
        if bool(is_mimo) and str(mixer_type).lower() in {"auto", "mamba3"}:
            from mamba_ssm.modules.mamba3 import Mamba3

            def factory(dim: int) -> nn.Module:
                return Mamba3(
                    d_model=dim,
                    d_state=int(d_state),
                    chunk_size=int(chunk_size),
                    is_mimo=True,
                    mimo_rank=int(mimo_rank),
                    headdim=int(headdim) if int(headdim) > 0 else 64,
                    is_outproj_norm=bool(outproj_norm),
                )

            return "mamba3", factory
        return _ORIGINAL_SELECT_MAMBA_FACTORY(
            mixer_type,
            d_state=d_state,
            chunk_size=chunk_size,
            is_mimo=is_mimo,
            headdim=headdim,
            outproj_norm=outproj_norm,
        )

    return _select_mamba_factory


class GatedPoolScore(nn.Module):
    def __init__(self, dim: int, num_heads: int, norm_type: str = "layernorm"):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = max(int(num_heads), 1)
        hidden = max(self.dim // 2, 1)
        self.norm = make_norm(self.dim, norm_type)
        self.value = nn.Linear(self.dim, hidden)
        self.gate = nn.Linear(self.dim, hidden)
        self.out = nn.Linear(hidden, self.num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.out(torch.tanh(self.value(x)) * torch.sigmoid(self.gate(x)))


def _expface_forward_from_embedding(
    self,
    embedding: torch.Tensor,
    labels: torch.Tensor | None = None,
    margin: float = 0.0,
) -> torch.Tensor:
    embedding = F.normalize(embedding, dim=-1)
    if self.class_centers == 1:
        weight = F.normalize(self.weight, dim=-1)
        logits = F.linear(embedding, weight)
    else:
        weight = F.normalize(self.weight.reshape(self.num_classes * self.class_centers, -1), dim=-1)
        center_logits = F.linear(embedding, weight).view(embedding.shape[0], self.num_classes, self.class_centers)
        logits = center_logits.max(dim=-1).values

    if labels is not None and margin > 0.0 and self.margin_type != "none":
        logits = logits.clone()
        target = logits.gather(1, labels.unsqueeze(1)).clamp(-0.9999999, 0.9999999)
        if self.margin_type == "expface":
            theta = torch.acos(target)
            margin_value = target.new_tensor(float(margin))
            phi = torch.cos(theta + margin_value * torch.exp(-theta))
            logits = logits.scatter(1, labels.unsqueeze(1), phi.to(dtype=logits.dtype))
        elif self.margin_type == "arcface":
            margin_value = float(margin)
            sine = torch.sqrt(torch.clamp(1.0 - target.square(), min=1e-7))
            phi = target * torch.cos(target.new_tensor(margin_value)) - sine * torch.sin(target.new_tensor(margin_value))
            logits = logits.scatter(1, labels.unsqueeze(1), phi.to(dtype=logits.dtype))
        else:
            logits = logits.scatter_add(
                1,
                labels.unsqueeze(1),
                logits.new_full((labels.shape[0], 1), -float(margin)),
            )
    return logits * self.scale


def _unknown_multiproto_forward_from_embedding(
    self,
    embedding: torch.Tensor,
    labels: torch.Tensor | None = None,
    margin: float = 0.0,
) -> torch.Tensor:
    embedding = F.normalize(embedding, dim=-1)
    if int(getattr(self, "class_centers", 1)) != 1 or self.weight.ndim != 2:
        raise RuntimeError("unknown multi-prototype head currently requires --class-centers 1")
    unknown_label = int(getattr(self, "unknown_label"))
    num_classes = int(getattr(self, "num_classes"))
    if not (0 <= unknown_label < num_classes):
        raise RuntimeError(f"invalid unknown_label={unknown_label} for num_classes={num_classes}")

    weight = F.normalize(self.weight, dim=-1)
    logits = F.linear(embedding, weight)
    extra = getattr(self, "unknown_extra_weight", None)
    if extra is not None and extra.numel() > 0:
        extra_weight = F.normalize(extra, dim=-1)
        unknown_center_logits = torch.cat(
            [logits[:, unknown_label : unknown_label + 1], F.linear(embedding, extra_weight)],
            dim=1,
        )
        tau = max(float(getattr(self, "unknown_logit_tau", 0.07)), 1e-4)
        unknown_logit = torch.logsumexp(unknown_center_logits / tau, dim=1) * tau
        logits = logits.clone()
        logits[:, unknown_label] = unknown_logit.to(dtype=logits.dtype)

    if labels is not None and margin > 0.0 and self.margin_type != "none":
        known_mask = labels != unknown_label
        if bool(known_mask.any()):
            logits = logits.clone()
            known_labels = labels[known_mask]
            target = logits[known_mask].gather(1, known_labels.unsqueeze(1)).clamp(-0.9999999, 0.9999999)
            if self.margin_type == "expface":
                theta = torch.acos(target)
                margin_value = target.new_tensor(float(margin))
                phi = torch.cos(theta + margin_value * torch.exp(-theta))
            elif self.margin_type == "arcface":
                margin_value = float(margin)
                sine = torch.sqrt(torch.clamp(1.0 - target.square(), min=1e-7))
                phi = target * torch.cos(target.new_tensor(margin_value)) - sine * torch.sin(target.new_tensor(margin_value))
            else:
                phi = target - float(margin)
            rows = torch.nonzero(known_mask, as_tuple=False).flatten()
            logits[rows, known_labels] = phi.squeeze(1).to(dtype=logits.dtype)
    return logits * self.scale


def _enable_unknown_multiproto_head(
    head: nn.Module,
    unknown_label: int,
    unknown_class_centers: int,
    unknown_logit_tau: float,
) -> None:
    if not isinstance(head, CosineMarginHead):
        raise RuntimeError("unknown multi-prototype class requires CosineMarginHead")
    if int(getattr(head, "class_centers", 1)) != 1 or getattr(head, "weight", None) is None or head.weight.ndim != 2:
        raise RuntimeError("unknown multi-prototype class currently requires --class-centers 1")
    num_classes = int(getattr(head, "num_classes"))
    unknown_label = int(unknown_label)
    unknown_class_centers = max(int(unknown_class_centers), 1)
    if not (0 <= unknown_label < num_classes):
        raise ValueError(f"unknown_label={unknown_label} is outside [0, {num_classes})")
    if unknown_class_centers <= 1:
        return
    embed_dim = int(head.weight.shape[1])
    extra_centers = unknown_class_centers - 1
    if not hasattr(head, "unknown_extra_weight"):
        param = nn.Parameter(torch.empty(extra_centers, embed_dim, dtype=head.weight.dtype, device=head.weight.device))
        nn.init.normal_(param, std=0.02)
        head.register_parameter("unknown_extra_weight", param)
    elif tuple(head.unknown_extra_weight.shape) != (extra_centers, embed_dim):
        raise RuntimeError(
            f"existing unknown_extra_weight shape {tuple(head.unknown_extra_weight.shape)} does not match "
            f"requested {(extra_centers, embed_dim)}"
        )
    head.unknown_label = unknown_label
    head.unknown_class_centers = unknown_class_centers
    head.unknown_logit_tau = float(unknown_logit_tau)
    head.forward_from_embedding = types.MethodType(_unknown_multiproto_forward_from_embedding, head)


class BurstMambaNet(_BaseBurstMambaNet):
    def __init__(
        self,
        *args,
        stem_output_norm: str = "layernorm",
        pool_score_norm: str = "layernorm",
        pool_score_type: str = "tanh",
        head_input_norm: str = "layernorm",
        mamba_mimo_rank: int = 4,
        unknown_label: int = -1,
        unknown_class_centers: int = 1,
        unknown_logit_tau: float = 0.07,
        **kwargs,
    ):
        if str(kwargs.get("mixer_type", "auto")).lower() in {"auto", "mamba3"}:
            _patch_tvm_ffi_for_tilelang_py312()
        requested_margin_type = str(kwargs.get("margin_type", "cosface")).lower()
        if requested_margin_type == "expface":
            kwargs = dict(kwargs)
            kwargs["margin_type"] = "arcface"
        should_patch_mimo = bool(kwargs.get("mamba_is_mimo", False)) and str(kwargs.get("mixer_type", "auto")).lower() in {"auto", "mamba3"}
        if should_patch_mimo:
            _ensure_mamba3_mimo_kernel()
            original_select = globals()["select_mamba_factory"]
            globals()["select_mamba_factory"] = _make_mimo_rank_select_factory(max(int(mamba_mimo_rank), 1))
            try:
                super().__init__(*args, **kwargs)
            finally:
                globals()["select_mamba_factory"] = original_select
        else:
            super().__init__(*args, **kwargs)
        if requested_margin_type == "expface" and isinstance(getattr(self, "head", None), CosineMarginHead):
            self.head.margin_type = "expface"
        if int(unknown_class_centers) > 1:
            label = int(unknown_label)
            if label < 0:
                label = int(getattr(self.head, "num_classes")) - 1
            _enable_unknown_multiproto_head(
                self.head,
                unknown_label=label,
                unknown_class_centers=int(unknown_class_centers),
                unknown_logit_tau=float(unknown_logit_tau),
            )
            self.unknown_label = label
            self.unknown_class_centers = int(unknown_class_centers)
            self.unknown_logit_tau = float(unknown_logit_tau)
        self.stem_output_norm = str(stem_output_norm).lower()
        if self.stem_output_norm not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unsupported stem_output_norm: {self.stem_output_norm!r}")
        if isinstance(getattr(self, "input", None), GatedTemporalStem):
            current_norm = getattr(self.input, "out_norm", None)
            if hasattr(current_norm, "normalized_shape"):
                dim = int(current_norm.normalized_shape[0])
            elif hasattr(current_norm, "weight"):
                dim = int(current_norm.weight.shape[0])
            else:
                dim = int(getattr(self, "head_embed_dim", 0))
            self.input.out_norm = make_norm(dim, self.stem_output_norm)

        self.pool_score_norm = str(pool_score_norm).lower()
        if self.pool_score_norm not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unsupported pool_score_norm: {self.pool_score_norm!r}")
        if isinstance(getattr(self, "pool", None), MaskedAttentiveStatsPool):
            self.pool_score_type = str(pool_score_type).lower()
            if self.pool_score_type not in {"tanh", "gated"}:
                raise ValueError(f"Unsupported pool_score_type: {self.pool_score_type!r}")
            if self.pool_score_type == "gated":
                num_heads = int(getattr(self.pool, "num_heads", 1))
                if num_heads <= 1 and hasattr(self.pool, "score") and len(self.pool.score) > 0:
                    out = self.pool.score[-1]
                    num_heads = int(getattr(out, "out_features", 1))
                self.pool.score = GatedPoolScore(self.pool.dim, num_heads, self.pool_score_norm)
            else:
                self.pool.score[0] = make_norm(self.pool.dim, self.pool_score_norm)
        else:
            self.pool_score_type = str(pool_score_type).lower()

        self.head_input_norm = str(head_input_norm).lower()
        if self.head_input_norm not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unsupported head_input_norm: {self.head_input_norm!r}")
        embedding = getattr(getattr(self, "head", None), "embedding", None)
        if embedding is not None:
            if hasattr(embedding, "net") and len(embedding.net) > 0:
                first_norm = embedding.net[0]
                if hasattr(first_norm, "normalized_shape"):
                    dim = int(first_norm.normalized_shape[0])
                elif hasattr(first_norm, "weight"):
                    dim = int(first_norm.weight.shape[0])
                else:
                    dim = 0
                if dim > 0:
                    embedding.net[0] = make_norm(dim, self.head_input_norm)
            elif hasattr(embedding, "norm"):
                current_norm = embedding.norm
                if hasattr(current_norm, "normalized_shape"):
                    dim = int(current_norm.normalized_shape[0])
                elif hasattr(current_norm, "weight"):
                    dim = int(current_norm.weight.shape[0])
                else:
                    dim = 0
                if dim > 0:
                    embedding.norm = make_norm(dim, self.head_input_norm)

        if (
            isinstance(getattr(self, "head", None), CosineMarginHead)
            and getattr(self.head, "margin_type", None) == "expface"
            and int(getattr(self.head, "unknown_class_centers", 1)) <= 1
        ):
            self.head.forward_from_embedding = types.MethodType(_expface_forward_from_embedding, self.head)


    def _sample_early_prefix_lengths(
        self,
        valid_lengths: torch.Tensor,
        num_positions: int,
        min_ratio: float = 0.05,
        max_ratio: float = 0.98,
    ) -> torch.Tensor:
        num_positions = max(int(num_positions), 1)
        min_ratio = float(min(max(min_ratio, 0.0), 1.0))
        max_ratio = float(min(max(max_ratio, min_ratio), 1.0))
        valid_lengths = valid_lengths.to(dtype=torch.long).clamp(min=1)
        min_prefix = torch.floor(valid_lengths.float() * min_ratio).to(dtype=torch.long).clamp(min=1)
        max_prefix = torch.ceil(valid_lengths.float() * max_ratio).to(dtype=torch.long).clamp(min=1)
        max_prefix = torch.minimum(max_prefix, valid_lengths)
        max_prefix = torch.maximum(max_prefix, min_prefix)
        span = (max_prefix - min_prefix + 1).clamp(min=1)
        offsets = torch.floor(torch.rand(valid_lengths.shape[0], num_positions, device=valid_lengths.device) * span[:, None]).to(dtype=torch.long)
        return min_prefix[:, None] + offsets

    def _attentive_pool_selected_prefixes(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        positions: torch.Tensor,
        group_size: int = 50,
    ) -> torch.Tensor:
        if not isinstance(getattr(self, "pool", None), MaskedAttentiveStatsPool) or self.pool_summary != "attentive":
            raise RuntimeError("early position loss currently requires --pool-summary attentive")
        batch_size, sample_count = positions.shape
        seq_len = x.shape[1]
        group_size = max(int(group_size), 1)
        arange = torch.arange(seq_len, device=x.device)
        scores = self.pool.score(x)
        prefix_representations: list[torch.Tensor] = []
        for start in range(0, sample_count, group_size):
            group_positions = positions[:, start : start + group_size]
            group_count = group_positions.shape[1]
            prefix_mask = (arange.view(1, 1, seq_len) < group_positions.unsqueeze(-1)) & mask[:, None, :]
            group_scores = scores[:, None, :, :].expand(batch_size, group_count, seq_len, scores.shape[-1])
            group_scores = group_scores.masked_fill(~prefix_mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
            weights = torch.softmax(group_scores, dim=2)
            mean = torch.einsum("bgth,btd->bghd", weights, x)
            second = torch.einsum("bgth,btd->bghd", weights, x.square())
            std = torch.sqrt(torch.clamp(second - mean.square(), min=1e-6))
            pooled = torch.cat([mean, std], dim=-1).reshape(
                batch_size * group_count,
                self.pool.num_heads * self.pool.dim * 2,
            )
            prefix_representations.append(self.pool.out_proj(pooled))
        return torch.cat(prefix_representations, dim=0)

    def forward_with_early_positions(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        labels: torch.Tensor | None = None,
        margin_scale: float = 1.0,
        num_positions: int = 50,
        min_ratio: float = 0.05,
        max_ratio: float = 0.98,
        group_size: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tokens, lengths = batch
        x, mask = self.forward_tokens(tokens, lengths)
        parts = self.make_representation_parts(x, mask)
        representation = self.adapter(self.representation_from_parts(parts))
        active_margin = self.margin * float(max(margin_scale, 0.0))
        logits, embedding = self.head.forward_with_embedding(
            representation,
            labels=labels if self.training else None,
            margin=active_margin,
        )

        valid_lengths = mask.sum(dim=1).to(dtype=torch.long).clamp(min=1)
        positions = self._sample_early_prefix_lengths(
            valid_lengths,
            num_positions=num_positions,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
        )
        batch_size, sample_count = positions.shape
        early_representation = self.adapter(self._attentive_pool_selected_prefixes(x, mask, positions, group_size=group_size))
        early_labels = None
        if labels is not None:
            early_labels = labels[:, None].expand(batch_size, sample_count).reshape(batch_size * sample_count)
        early_logits, _early_embedding = self.head.forward_with_embedding(
            early_representation,
            labels=early_labels if self.training else None,
            margin=active_margin,
        )
        return logits, embedding, early_logits, early_labels
