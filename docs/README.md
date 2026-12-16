# Documentation index

| Document | Contents |
|---|---|
| [pipeline.md](pipeline.md) | End-to-end pipeline, directory conventions, per-person runbook and troubleshooting (Chinese). |
| [modules.md](modules.md) | Map of the four `src/` stage packages and their boundaries. |
| [cycle_aware_fusion.md](cycle_aware_fusion.md) | The active fusion model: architecture, losses, Hydra config tree, training and evaluation protocol. |
| [triangulation.md](triangulation.md) | Triangulated pseudo-reference: cameras, extrinsics estimation, outputs and validation. |
| [research/](research/) | Protocols and results behind the manuscript: external baselines, same-view controls, laboratory validation, the checkpoint reproducibility check of 2026-09-23 and the module ablation of v1.1. |
| [figures/](figures/) | Figures of the laboratory validation report, written by `python -m fusion benchmark-lab report`. |

Earlier reports, notes on the retired rotation-aware model and the old
pipeline diagrams were removed on 2026-12-16; they remain in the Git history.
