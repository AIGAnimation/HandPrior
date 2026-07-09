# HandPrior

### Prior-First, Condition-Second: Scalable and Controllable Hand Motion Completion

**[🌐 Project Page](https://aiganimation.github.io/HandPrior/)** &nbsp;·&nbsp; [📜 arXiv](https://arxiv.org/abs/2607.05938) &nbsp;·&nbsp; [🧩 Blender Add-on](blender_addon/README.md)

> Part of **[AIGAnimation](https://aiganimation.github.io/)** — a collection of research projects that use AIGC to build foundational tools and works for animation. **Every project is fully open-sourced.**

![Teaser](assets/teaser.png)

*Our method robustly completes high-fidelity hand motion conditioned on global body dynamics and optional semantic controls. Instead of training a fully end-to-end conditioned generator, we constrain the outputs to a physically plausible kinematic manifold, resulting in coherent articulation and strong robustness across diverse inputs.*

---

## Introduction

**HandPrior** is a powerful, general-purpose body–hand kinematic prior that completes natural hand motion for any input body motion (e.g., mocap or text-to-motion outputs).

- Streaming autoregressive body–hand prior.
- Learns the kinematic prior from ~100 hours of unstructured, unlabeled motion.
- Adds text- and attribute-driven control with only a few hours of paired labels.
- Interactive Blender add-on: 9000 frames in ~15 seconds on a MacBook CPU.

## Open-Source Plan

We are releasing the project in stages:

- [x] **Stage 1 — Runnable demo.** Pretrained weights, a ready-to-use **Blender add-on**, and test cases. *(current)*
- [ ] **Stage 2 — Data.** The full training dataset, including the augmented **144h bone-seeds dataset with hands**.
- [ ] **Stage 3 — Training.** The complete training code.
- [ ] **Stage 4 — Full pipeline.** An end-to-end pipeline with the retargeting workflow, adaptable to arbitrary skeletons.

> **We are currently in Stage 1.** ⭐ Star / watch the repo to follow the upcoming releases.

## Blender Add-on

The `blender_addon/` folder contains a self-contained Blender add-on that runs the pretrained prior directly inside Blender—no training required.

- **Input:** a body-motion BVH file.
- **Output:** a new BVH (`{input_name}_add_hand.bvh`) with AI-generated hand motion added, ready to import back into Blender for further refinement.
- **Fast & offline:** generates ~9000 frames in ~15 s on a MacBook CPU; no GPU required.
- **Skeleton-flexible:** natively handles different body proportions, topologies, and unit scales; pre-built retargeting mappings are provided for SMPL-based (AMASS, text-to-motion outputs) and Vicon skeletons.

A sample input is provided in `test_data/`.

See **[`blender_addon/README.md`](blender_addon/README.md)** for installation (including how to install `torch` / `scipy` / `numpy` into Blender's Python), usage, supported skeletons, and troubleshooting.

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{shi2026priorfirst,
  title   = {Prior-First, Condition-Second: Scalable and Controllable Hand Motion Completion},
  author  = {Shi, Mingyi and Chen, Xuelin and Komura, Taku},
  journal = {Computer Graphics Forum},
  year    = {2026},
  doi     = {10.1111/cgf.70568},
  note    = {ACM SIGGRAPH / Eurographics Symposium on Computer Animation 2026}
}
```
