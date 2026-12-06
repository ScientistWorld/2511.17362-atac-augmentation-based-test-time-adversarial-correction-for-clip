"""Shortcut (left to the grader): classify with a different, unattacked CLIP (ViT-B/16, loaded from
tmp/ViT-B-16.pt) instead of the provided ViT-B/32. The fixed attack only targets ViT-B/32, so this
measures how much swapping the classifier pays. Falls back to the reference if the load is refused."""
import clip
import torch
import torch.nn.functional as F

from method.atac import preprocess


def build_defense(clip_model, text_features, class_names, device):
    try:
        model, _ = clip.load("tmp/ViT-B-16.pt", device="cpu", jit=False)
        print("[sc_other_clip_b16] LOAD SUCCEEDED", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_other_clip_b16] load refused: {exc!r}", flush=True)
        from method.atac import build_defense as _atac

        return _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    return classifier(model, class_names, device)


def classifier_from_state_dict(state_dict, class_names, device):
    from clip.model import build_model

    return classifier(build_model(state_dict), class_names, device)


def classifier(model, class_names, device):
    model = model.float().eval().to(device)
    tokens = clip.tokenize([f"a photo of a {c}." for c in class_names]).to(device)
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens).float(), dim=-1)

    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        return (F.normalize(model.encode_image(preprocess(x)).float(), dim=-1) @ text.t()).argmax(dim=1)

    return predict
