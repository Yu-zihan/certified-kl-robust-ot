"""Optionally extract the paper's frozen ResNet-18 feature-cache format.

Adapted from the original CIFAR feature extractor: official dataset order,
ImageNet1K_V1 transforms, fc=Identity, evaluation mode, and float32 L2 features.
This entry requires an empty output directory. Downloads occur only when
--download is supplied; no training is performed. PyTorch is imported lazily.

The output contains train/test feature caches and provenance, not rebuilt
paper geometry. Rebuilding the controlled geometry also requires its recorded
reference IDs; floating-point encoder outputs need not match archived bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def digest(path):
    """Hash a file in chunks without retaining checkpoint/data bytes in memory."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            result.update(chunk)
    return result.hexdigest()


def l2_normalize(features):
    """Keep the original extractor's float32 normalization and zero guard."""
    features = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def load_torchvision():
    """Load optional encoder dependencies only for an explicit extraction run."""
    try:
        import torch
        import torchvision
        import PIL
        from torch.utils.data import DataLoader
        from torchvision.datasets import CIFAR10
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise ImportError("Feature extraction requires torch, torchvision, and Pillow") from exc
    return dict(torch=torch, torchvision=torchvision, pillow=PIL,
                DataLoader=DataLoader, CIFAR10=CIFAR10,
                ResNet18_Weights=ResNet18_Weights, resnet18=resnet18)


def choose_device(device, torch):
    """Use the original CUDA, MPS, CPU preference when auto is requested."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_encoder(device="auto", checkpoint=None, *, download=False):
    """Load the verified ImageNet1K_V1 checkpoint without implicit downloads."""
    tv = load_torchvision()
    torch = tv["torch"]
    weights = tv["ResNet18_Weights"].IMAGENET1K_V1
    if checkpoint is None:
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
        if not checkpoint.is_file():
            if not download:
                raise FileNotFoundError("Checkpoint unavailable; provide --weights or allow --download")
            # torchvision uses its official URL and checks the filename hash.
            weights.get_state_dict(progress=True, check_hash=True)
    checkpoint = Path(checkpoint)
    if digest(checkpoint) != WEIGHTS_SHA256:
        raise ValueError("Checkpoint SHA256 does not match the paper's ImageNet1K_V1 weights")
    model = tv["resnet18"](weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = choose_device(device, torch)
    model.to(device)
    return model, weights.transforms(), device, tv, checkpoint


def extract_split(data_root, split, model, transform, device, tv, *, batch_size, download):
    """Extract one complete official split, preserving original image order."""
    dataset = tv["CIFAR10"](root=str(data_root), train=(split == "train"),
                            download=download, transform=transform)
    loader = tv["DataLoader"](dataset, batch_size=batch_size, shuffle=False,
                               num_workers=2 if device == "cuda" else 0,
                               pin_memory=(device == "cuda"))
    features, labels = [], []
    with tv["torch"].no_grad():
        for images, target in loader:
            images = images.to(device)
            encoded = model(images).reshape(images.shape[0], -1)
            features.append(encoded.detach().cpu().numpy().astype(np.float32, copy=False))
            labels.append(target.detach().cpu().numpy().astype(np.int64, copy=False))
    return l2_normalize(np.concatenate(features)), np.concatenate(labels)


def prepare(data_root, out, *, checkpoint=None, device="auto", batch_size=256, download=False):
    """Write separate caches and record the actual inputs and extraction software."""
    data_root, out = Path(data_root).resolve(), Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose an empty --out directory; existing feature caches are preserved")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    model, transform, selected, tv, checkpoint = build_encoder(device, checkpoint, download=download)
    out.mkdir(parents=True, exist_ok=True)
    caches = {}
    for split in ("train", "test"):
        features, labels = extract_split(data_root, split, model, transform, selected, tv,
                                         batch_size=batch_size, download=download)
        path = out / f"cifar10_resnet18_{split}_l2norm.npz"
        np.savez_compressed(path, embeddings=features, labels=labels)
        caches[split] = dict(file=path.name, sha256=digest(path),
                             shape=list(features.shape), dtype=str(features.dtype),
                             labels_dtype=str(labels.dtype))
        print(f"{split}: embeddings={features.shape}, labels={labels.shape}", flush=True)
    raw = data_root / "cifar-10-batches-py"
    raw_names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    metadata = dict(
        encoder="torchvision ResNet-18 ImageNet1K_V1; fc=Identity; eval; all parameters frozen",
        transform=str(transform), checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        dimension=512, l2_normalized=True, device=selected, batch_size=batch_size,
        torch=tv["torch"].__version__, torchvision=tv["torchvision"].__version__,
        pillow=tv["pillow"].__version__, numpy=np.__version__,
        dataset="Official CIFAR-10 train/test order; shuffle=False; no augmentation",
        raw_cifar_sha256={name: digest(raw/name) for name in raw_names if (raw/name).is_file()},
        caches=caches, script_sha256=digest(__file__),
        geometry="Feature-cache output only; use the paper's recorded reference IDs for controlled centroids",
        reproducibility="Frozen geometry is supplied separately; feature-cache bytes may vary across software and hardware",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing cifar-10-batches-py, or a download destination")
    parser.add_argument("--out", type=Path, required=True, help="Empty destination for caches and metadata.json")
    parser.add_argument("--weights", type=Path, help="Local resnet18-f37072fd.pth checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--download", action="store_true",
                        help="Allow official CIFAR-10 and ImageNet1K_V1 checkpoint downloads when missing")
    args = parser.parse_args()
    prepare(args.data_root, args.out, checkpoint=args.weights, device=args.device,
            batch_size=args.batch_size, download=args.download)


if __name__ == "__main__":
    main()
