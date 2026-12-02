import torch.nn as nn

import config


def build_model(
    num_classes: int,
    model_name: str = config.MODEL_NAME,
    pretrained: bool = True,
    dropout: float = config.DROPOUT,
) -> nn.Module:
    """Build EfficientNet-B0 classifier using timm (with efficientnet_pytorch fallback)."""
    try:
        import timm

        timm_name = model_name.replace("-", "_")
        return timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
    except ImportError:
        from efficientnet_pytorch import EfficientNet

        eff_name = model_name.replace("_", "-")
        if pretrained:
            model = EfficientNet.from_pretrained(eff_name, num_classes=num_classes)
        else:
            model = EfficientNet.from_name(eff_name, num_classes=num_classes)
        return model
