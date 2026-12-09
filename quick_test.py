"""Quick smoke test for the CMSC-DETR structure-consistency backbone.

This script builds the multimodal backbone (SSAG + DSCF) and runs a single
forward pass on synthetic inputs. It does not require the dataset, pretrained
weights, or a GPU, so it can be used to verify the installation:

    python quick_test.py
"""

import torch

from models.dqdetr.dwt_2 import build_dwt_backbone


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    modalities = ["sla", "ssh", "sst", "chl"]
    model = build_dwt_backbone(num_classes=2, modalities=modalities)
    model = model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Built CMSC-DETR backbone with {n_params:,} parameters.")

    # Each modality is represented as a 3-channel image.
    height, width = 128, 128
    inputs = [torch.randn(1, 3, height, width, device=device) for _ in modalities]

    with torch.no_grad():
        outputs = model(inputs)

    expected_channels = [256, 512, 1024, 2048]
    assert len(outputs) == 4, f"expected 4 stages, got {len(outputs)}"
    for stage, (out, channels) in enumerate(zip(outputs, expected_channels)):
        assert out.shape[1] == channels, f"stage {stage}: {out.shape}"
        assert torch.isfinite(out).all(), f"stage {stage} produced non-finite values"
        print(f"stage {stage}: {tuple(out.shape)}")

    print("Quick test passed.")


if __name__ == "__main__":
    main()
