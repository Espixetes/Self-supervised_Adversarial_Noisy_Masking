# SANM: Learning with Noisy Labels – a PyTorch reimplementation

An independent, from-scratch reimplementation of
**"Learning with Noisy Labels via Self-supervised Adversarial Noisy Masking"**
(Tu et al., CVPR 2023). Built as a learning project; not affiliated with the authors.

> **Status: work in progress.** See the checklist below for what is done.

## About the paper

Deep networks first learn clean patterns and then memorize noisy labels,
which hurts test accuracy. SANM regularizes training by masking the most
activated region of each image (found via class activation maps), with a mask
size that depends on how likely the label is to be noisy (estimated with a
2-component Gaussian mixture model on per-sample loss). The label is softened
accordingly, and an auxiliary decoder reconstructs the original image from the
masked one, which gives a noise-free training signal.

## Goals

- Implement the method from the paper text only, documenting every design
  decision and ambiguity.
- Compare a plain cross-entropy baseline with SANM on CIFAR-10 with
  symmetric label noise.
- Keep the code tested and the experiments reproducible (fixed seeds, saved
  noisy labels).

## Progress

- [x] Symmetric noise generator with saved labels and a noise mask
- [x] Command-line script and validation on load
- [x] Noisy CIFAR-10 dataset wrapper with augmentation
- [x] PreAct ResNet-18 (returns logits and feature map)
- [x] Training loop with logging and checkpoints
- [ ] Baseline (cross-entropy) and memorization curve
- [x] CAM, GMM, adversarial masking, noisy label regularization
- [ ] Self-supervised masking reconstruction (decoder)
- [ ] Experiments, ablation, results table

## Usage

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision numpy

# generate noisy labels (saved to results/noisy_labels/)
python main.py --tau 0.5 --seed 42
python main.py --tau 0.8 --seed 42
```

Noise definition: for a fraction `tau` of training samples, the label is
replaced by a different class chosen uniformly at random, so the actual noise
rate equals `tau`.

## Planned deviations from the paper

Shorter training schedule and a single seed because of limited compute.
All deviations and ambiguities in the paper will be listed here.

## Reference

Y. Tu, B. Zhang, Y. Li, L. Liu, J. Li, J. Zhang, Y. Wang, C. Wang, C. Zhao.
*Learning with Noisy Labels via Self-supervised Adversarial Noisy Masking.* CVPR 2023.