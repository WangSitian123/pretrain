import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .data_pipeline import PairSets


def _preview_bad_feature_indices(mask: torch.Tensor, max_items: int = 8) -> List[int]:
    indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    if len(indices) <= max_items:
        return indices
    return indices[:max_items]


def subject_stratified_norm(out: torch.Tensor, sub_id: torch.Tensor) -> torch.Tensor:
    out_norm = out.clone()
    for subject_id in sub_id.unique():
        subject_mask = sub_id == subject_id
        out_subject = out[subject_mask]
        flat_subject = out_subject.reshape(-1, out_subject.shape[-1])
        mean = flat_subject.mean(dim=0)
        std = flat_subject.std(dim=0, unbiased=False)
        invalid_std_mask = (~torch.isfinite(std)) | (std <= 0)
        if torch.any(invalid_std_mask):
            preview = _preview_bad_feature_indices(invalid_std_mask)
            values = std[invalid_std_mask][:8].detach().cpu().tolist()
            raise ValueError(
                "Invalid subject-wise std detected before subject_stratified_norm: "
                f"subject_id={int(subject_id.item())}, "
                f"bad_feature_indices={preview}, values={values}, "
                f"total_bad={int(invalid_std_mask.sum().item())}, "
                f"subject_sample_count={int(subject_mask.sum().item())}"
            )
        out_norm[subject_mask] = (out_subject - mean) / std
    return out_norm


class SpatialChannelProjection(nn.Module):
    def __init__(self, n_channels: int = 59):
        super().__init__()
        self.proj = nn.Linear(n_channels, n_channels)
        self.norm = nn.LayerNorm(n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        x_t = self.proj(x_t)
        x_t = self.norm(x_t)
        return x_t.transpose(1, 2)


class EEGTokenEmbedding(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_channels: int = 59,
        in_dim: int = 5,
        use_spatial_projection: bool = True,
    ):
        super().__init__()
        self.use_spatial_projection = use_spatial_projection
        self.spatial_proj = SpatialChannelProjection(n_channels=n_channels)
        self.token_proj = nn.Linear(in_dim, d_model)
        self.channel_pos = nn.Parameter(torch.randn(n_channels, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_spatial_projection:
            x = self.spatial_proj(x)
        token_e = self.token_proj(x)
        token_e = token_e + self.channel_pos.unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, token_e], dim=1)
        return tokens


class ConditionEmbeddings(nn.Module):
    def __init__(self, d_model: int, n_subjects: int = 12, n_days: int = 10, cond_dim: int = 32):
        super().__init__()
        self.subject_embed = nn.Embedding(n_subjects, cond_dim)
        self.day_embed = nn.Embedding(n_days, cond_dim)
        self.shared_subject_embed = nn.Parameter(torch.randn(cond_dim) * 0.02)
        self.shared_day_embed = nn.Parameter(torch.randn(cond_dim) * 0.02)
        self.subject_proj = nn.Linear(cond_dim, d_model)
        self.day_proj = nn.Linear(cond_dim, d_model)

    def subject_query(self, sub_id: torch.Tensor) -> torch.Tensor:
        return self.subject_proj(self.subject_embed(sub_id))

    def day_query(self, day_id: torch.Tensor) -> torch.Tensor:
        return self.day_proj(self.day_embed(day_id))

    def shared_subject_query(self, batch_size: int) -> torch.Tensor:
        query = self.subject_proj(self.shared_subject_embed.unsqueeze(0))
        return query.expand(batch_size, -1)

    def shared_day_query(self, batch_size: int) -> torch.Tensor:
        query = self.day_proj(self.shared_day_embed.unsqueeze(0))
        return query.expand(batch_size, -1)


class SingleHeadConditionedCrossAttention(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, cond_q: Optional[torch.Tensor], tokens: torch.Tensor) -> torch.Tensor:
        bsz, tlen, d_model = tokens.shape

        if cond_q is None:
            q = self.q_proj(tokens)
        else:
            q = self.q_proj(cond_q).unsqueeze(1).expand(bsz, tlen, d_model)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)

        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(d_model)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = self.o_proj(out)
        return out


class ConditionedTransformerEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.layer1 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.layer2 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.layer3 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.layer4 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.layer5 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.layer6 = SingleHeadConditionedCrossAttention(d_model=d_model, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.norm5 = nn.LayerNorm(d_model)
        self.norm6 = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        sub_q: Optional[torch.Tensor],
        day_q: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h1 = self.layer1(cond_q=sub_q, tokens=tokens)
        x1 = self.norm1(tokens + h1)
        h2 = self.layer2(cond_q=day_q, tokens=x1)
        x2 = self.norm2(x1 + h2)
        h3 = self.layer3(cond_q=sub_q, tokens=x2)
        x3 = self.norm3(x2 + h3)
        h4 = self.layer4(cond_q=day_q, tokens=x3)
        x4 = self.norm4(x3 + h4)
        h5 = self.layer5(cond_q=sub_q, tokens=x4)
        x5 = self.norm5(x4 + h5)
        h6 = self.layer6(cond_q=day_q, tokens=x5)
        x6 = self.norm6(x5 + h6)
        return x6


class ProjectionHead(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StandardTransformerBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        nhead = self._resolve_nhead(d_model)
        ffn_dim = d_model * 4
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def _resolve_nhead(d_model: int) -> int:
        for nhead in (8, 4, 2, 1):
            if d_model % nhead == 0:
                return nhead
        return 1

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        x = self.norm1(tokens + self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        return self.norm2(x + self.dropout2(ffn_out))


class SubjectDayConditionedContrastiveModel(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        d_model = cfg["model"]["d_model"]
        proj_hidden = cfg["model"]["projection_hidden"]
        d_z = cfg["model"]["D_z"]
        dropout = cfg["model"]["dropout"]
        reg_hidden = cfg["model"].get("regression_hidden", proj_hidden)
        reg_out_dim = cfg["model"].get("regression_out_dim", 11)
        self.condition_q_mode = str(cfg["model"].get("condition_q_mode", "subject_day_specific")).strip().lower()
        self.use_subject_stratified_norm = bool(cfg["model"].get("use_subject_stratified_norm", False))
        use_spatial_projection = bool(cfg["model"].get("use_spatial_projection", True))

        self.embed = EEGTokenEmbedding(
            d_model=d_model,
            n_channels=59,
            in_dim=5,
            use_spatial_projection=use_spatial_projection,
        )
        self.cond = ConditionEmbeddings(
            d_model=d_model,
            n_subjects=cfg["data"]["num_subjects"],
            n_days=cfg["data"]["num_days"],
            cond_dim=cfg["model"]["condition_dim"],
        )
        self.encoder = ConditionedTransformerEncoder(d_model=d_model, dropout=dropout)
        self.contrastive_transformer = StandardTransformerBlock(d_model=d_model, dropout=dropout)
        self.projector = ProjectionHead(d_model=d_model, hidden_dim=proj_hidden, out_dim=d_z, dropout=dropout)
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, reg_hidden),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(reg_hidden, reg_out_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        sub_id: torch.Tensor,
        day_id: torch.Tensor,
        compute_contrastive: bool = True,
    ) -> Dict[str, torch.Tensor]:
        input_tokens = self.embed(x)
        if self.condition_q_mode == "shared_subject_day":
            sub_q: Optional[torch.Tensor] = self.cond.shared_subject_query(input_tokens.shape[0])
            day_q: Optional[torch.Tensor] = self.cond.shared_day_query(input_tokens.shape[0])
        elif self.condition_q_mode == "token_self":
            sub_q = None
            day_q = None
        else:
            sub_q = self.cond.subject_query(sub_id)
            day_q = self.cond.day_query(day_id)

        backbone_tokens = self.encoder(tokens=input_tokens, sub_q=sub_q, day_q=day_q)
        if self.use_subject_stratified_norm:
            backbone_tokens = subject_stratified_norm(backbone_tokens, sub_id)
        regression_cls = backbone_tokens[:, 0, :]
        y_hat = self.reg_head(regression_cls)

        outputs = {
            "input_tokens": input_tokens,
            "backbone_tokens": backbone_tokens,
            "regression_cls": regression_cls,
            "y_hat": y_hat,
            "cls": regression_cls,
        }
        if compute_contrastive:
            contrastive_tokens = self.contrastive_transformer(backbone_tokens)
            if self.use_subject_stratified_norm:
                contrastive_tokens = subject_stratified_norm(contrastive_tokens, sub_id)
            contrastive_cls = contrastive_tokens[:, 0, :]
            z = self.projector(contrastive_cls)
            outputs.update(
                {
                    "contrastive_tokens": contrastive_tokens,
                    "contrastive_cls": contrastive_cls,
                    "z": z,
                    "tokens": contrastive_tokens,
                }
            )
        else:
            outputs["tokens"] = backbone_tokens

        return outputs


class SupervisedContrastiveEuclideanLoss(nn.Module):
    def __init__(self, tau: float):
        super().__init__()
        self.tau = tau

    def forward(
        self,
        z: torch.Tensor,
        batch_local_idx: torch.Tensor,
        memory_bank: torch.Tensor,
        pair_sets: PairSets,
    ) -> torch.Tensor:
        losses: List[torch.Tensor] = []
        for b in range(z.shape[0]):
            anchor_local = int(batch_local_idx[b].item())
            anchor_z = z[b].unsqueeze(0)

            pos_local = pair_sets.positives[anchor_local].to(batch_local_idx.device)
            neg_local = pair_sets.negatives[anchor_local].to(batch_local_idx.device)

            cand_local = torch.cat([pos_local, neg_local], dim=0)
            cand_z = memory_bank[cand_local]

            sim_all = -torch.sum((anchor_z - cand_z) ** 2, dim=1)
            pos_cnt = pos_local.shape[0]
            sim_pos = sim_all[:pos_cnt]

            log_den = torch.logsumexp(sim_all / self.tau, dim=0)
            li = -((sim_pos / self.tau - log_den).mean())
            losses.append(li)

        return torch.stack(losses).mean()
