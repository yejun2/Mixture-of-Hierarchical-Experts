# Upstream code and attribution

MoH builds on [CompVis/ZigMa](https://github.com/CompVis/zigma). The root
`LICENSE.txt` preserves its Apache-2.0 license. The model, transport, training
and data-loading code derives from that research stack; MoH adds hierarchical
routing, encoder/decoder components and inference acceleration.

The following source dependencies are included because MoH uses local changes:

| Directory | Upstream | License |
| --- | --- | --- |
| `dis_mamba/` | [state-spaces/mamba](https://github.com/state-spaces/mamba) | Apache-2.0; see its `LICENSE` and `AUTHORS` |
| `dis_causal_conv1d/` | [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) | BSD-3-Clause; see its `LICENSE` and `AUTHORS` |

Their original notices remain in the included source. Both directories are
part of the public source tree and must be committed. Prebuilt `.so` files and
build output are excluded.

Release changes include removal of unreachable experimental definitions,
portable configuration/checkpoint handling, image-only FID entry points, and
the BF16 CUDA graph runner. The retained model definitions preserve their
research-source computation. See `docs/RELEASE_SCOPE.md`.

Security preparation also restricts deserialization in the vendored Mamba HF
weight helper to `weights_only=True`. The native model/kernel computations
are unchanged. See `SECURITY.md` for the pinned runtime's remaining advisories.
