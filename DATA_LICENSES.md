# Data attribution and license scope

The repository's [MIT License](LICENSE) applies to the contributed software and
documentation. Third-party datasets retain their own terms.

## CIFAR-10N human annotations

The original annotation attribution and license statement are preserved below. This compact release supplies
frozen histograms, batch indices, and the portable annotation arrays at
`experiments/data/human/input_audit/human_labels.npz` for checking the original
label-to-histogram construction. Those arrays retain the dataset's CC BY-NC 4.0
terms. The official PyTorch file `CIFAR-10_human.pt` named in the original record
is not included in the compact release.

> CIFAR-10N human labels: UCSC-REAL, Wei et al., Learning with Noisy Labels Revisited (ICLR 2022).
>
> Official source: https://github.com/UCSC-REAL/cifar-10-100n
> Paper: https://arxiv.org/abs/2110.12088
> Repository snapshot: 49df7d8a69e355470c77c1c2f2424916325a394b
> License: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).
> License terms: https://github.com/UCSC-REAL/cifar-10-100n/blob/main/LICENSE.md
> Public license: https://creativecommons.org/licenses/by-nc/4.0/legalcode.en
>
> CIFAR-10_human.pt is the unmodified official PyTorch-order label file.
> human_labels.npz stores exactly the same six integer arrays in portable NumPy format; label values and ordering are unchanged.
> This data is supplied without warranties under the original license; no endorsement by the dataset authors is implied.

The MIT code license does not relicense the original annotations. Their
attribution is preserved with the saved-input workflows.

## CIFAR-10 geometry and pretrained features

The studies use frozen class-centroid costs derived from CIFAR-10 and an
ImageNet-pretrained torchvision ResNet-18 encoder. The repository stores the
prepared geometry and its feature provenance. Historical provenance identifies
the checkpoint, preprocessing and hashes; recorded local paths document the
original run.

Dataset reference: Alex Krizhevsky, *Learning Multiple Layers of Features from
Tiny Images*, University of Toronto, 2009. See the
[official CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html).
The saved-input computation needs no pretrained checkpoint download. Any
separate use or redistribution of original images or model weights follows the
terms supplied with those materials.
