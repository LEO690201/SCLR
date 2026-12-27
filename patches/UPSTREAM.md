# OmniX Integration Patch

The OmniX trajectory implementation is based on the public OmniX repository at
commit `5c6c8928f85552d78bb80cd8b9bbc36f7b4987db`. The patch in
`omnix_trajectory.patch` targets
`src/models/components/trajectory.py` from that commit.

The patch adds the inference-time query-support, temporal coefficient, and
SE(3) reconstruction paths used by SCLR. It leaves the upstream checkout in
`external/OmniX` and changes only the trajectory component. Run
`scripts/apply_omnix_patch.sh` to apply it. The script checks the upstream file
hash and stops if the checkout differs from the pinned source.

Upstream project: <https://github.com/yanqinJiang/OmniX>

