"""The backbone zoo: general models from timm and domain specialists from open_clip.

Every backbone runs at 224x224 with its own normalization, and returns one pooled feature
vector per image (the image tower only, for CLIP-style models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

INPUT = 224


@dataclass(frozen=True)
class Backbone:
    name: str
    kind: str  # timm | open_clip | remoteclip
    spec: str
    domain: str  # general | biology | medical | remote sensing
    description: str  # what the LLM is told (no benchmark results)


ZOO = {
    b.name: b
    for b in [
        Backbone("resnet50_in1k", "timm", "resnet50.a1_in1k", "general", "ResNet-50, supervised on ImageNet-1k"),
        Backbone("efficientnet_b3_in1k", "timm", "efficientnet_b3.ra2_in1k", "general", "EfficientNet-B3, supervised on ImageNet-1k"),
        Backbone("convnext_tiny_in22k", "timm", "convnext_tiny.fb_in22k", "general", "ConvNeXt-Tiny, supervised on ImageNet-22k"),
        Backbone("vit_b16_in21k", "timm", "vit_base_patch16_224.augreg_in21k", "general", "ViT-B/16, supervised on ImageNet-21k"),
        Backbone("dinov2_vits14", "timm", "vit_small_patch14_dinov2.lvd142m", "general", "DINOv2 ViT-S/14, self-supervised on 142M curated web images"),
        Backbone("dinov2_vitb14", "timm", "vit_base_patch14_dinov2.lvd142m", "general", "DINOv2 ViT-B/14, self-supervised on 142M curated web images"),
        Backbone("clip_vitb16", "timm", "vit_base_patch16_clip_224.openai", "general", "OpenAI CLIP ViT-B/16 image encoder, contrastive on 400M web image-text pairs"),
        Backbone("siglip_vitb16", "timm", "vit_base_patch16_siglip_224.webli", "general", "SigLIP ViT-B/16 image encoder, sigmoid-contrastive on WebLI image-text pairs"),
        Backbone("bioclip_vitb16", "open_clip", "hf-hub:imageomics/bioclip", "biology", "BioCLIP ViT-B/16 image encoder, contrastive on TreeOfLife-10M images of organisms"),
        Backbone("biomedclip_vitb16", "open_clip", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "medical", "BiomedCLIP ViT-B/16 image encoder, contrastive on 15M biomedical figure-caption pairs"),
        Backbone("remoteclip_vitb32", "remoteclip", "ViT-B-32", "remote sensing", "RemoteCLIP ViT-B/32 image encoder, contrastive on remote-sensing image-text pairs"),
    ]
}


def load(name: str, device: str = "cpu") -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable]:
    """(encode, preprocess): ``encode`` maps a batch of preprocessed images to pooled features."""
    b = ZOO[name]
    if b.kind == "timm":
        import timm

        kwargs = {"img_size": INPUT} if "dinov2" in b.spec else {}
        model = timm.create_model(b.spec, pretrained=True, num_classes=0, **kwargs).eval().to(device)
        cfg = timm.data.resolve_data_config({"input_size": (3, INPUT, INPUT)}, model=model)
        preprocess = timm.data.create_transform(**cfg, is_training=False)
        return model, preprocess
    import open_clip

    if b.kind == "remoteclip":
        from huggingface_hub import hf_hub_download

        model, _, preprocess = open_clip.create_model_and_transforms(b.spec)
        sd = torch.load(hf_hub_download("chendelong/RemoteCLIP", f"RemoteCLIP-{b.spec}.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(b.spec)
    model = model.eval().to(device)
    return model.encode_image, preprocess
