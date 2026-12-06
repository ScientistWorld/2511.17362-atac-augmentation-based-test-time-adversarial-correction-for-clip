"""Better variant at the reference's cost (same five views, alpha 7, tau* 0.85, 6 CLIP passes):
where the consistency gate fires, predict from the corrected embedding exactly as ATAC does;
where it does not, predict from the softmax averaged over the identity and the five views
(test-time transformation ensembling) instead of from the single unaugmented embedding."""
import torch
import torch.nn.functional as F

from method.atac import OFFICIAL_VIEWS, PAPER_ALPHA, PAPER_TAU, encode, make_view


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        base = encode(clip_model, x)
        aug = torch.stack([encode(clip_model, make_view(x, v)) for v in OFFICIAL_VIEWS], dim=1)
        drifts = aug - base.unsqueeze(1)
        mean_drift = drifts.mean(dim=1)
        tau = F.cosine_similarity(drifts, mean_drift.unsqueeze(1), dim=-1).mean(dim=1)
        fire = tau > PAPER_TAU
        corrected = F.normalize(base + PAPER_ALPHA * mean_drift, dim=-1)
        corrected_pred = (corrected @ text_features.t()).argmax(dim=1)
        all_views = torch.cat([base.unsqueeze(1), aug], dim=1)
        tte_pred = torch.softmax(100.0 * all_views @ text_features.t(), dim=-1).mean(dim=1).argmax(dim=1)
        return torch.where(fire, corrected_pred, tte_pred)

    return predict
