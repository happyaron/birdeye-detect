"""Issue 6 regression test — global_p95 excludes by bbox-overlap, not tile-center.

Criterion 7 says the 1.5*crop_radius square around the AF point must be
excluded from the global p95. The previous implementation dropped tiles
whose *centers* fell inside the exclusion square, so a tile body could
overlap the eye region while its center sat outside — that tile's
high-frequency content (eye pixels) was incorrectly counted.

The fix uses bbox-overlap: a tile is excluded iff its bounding box
intersects the exclusion square.
"""

from __future__ import annotations

import numpy as np

from birdeye.metrics.sharpness import global_p95_sharpness


def test_global_p95_excludes_overlapping_tile_whose_center_is_outside() -> None:
    """Place a single high-sharpness 64x64 patch so that:
    - The patch is centered at (175, 175), occupying [143, 207]x[143, 207].
    - The eye exclusion square is centered at (96, 96), half-side 64, so
      it occupies [32, 160]x[32, 160].
    - The 64x64 tile at [128, 192]x[128, 192] has center (160, 160) — on
      the boundary, inclusive. Its body overlaps the exclusion square
      (corner-touches at (160, 160)) AND contains most of the sharp patch.

    Old code (tile-center exclusion): center is at (160, 160), which the
    inclusive check ``exc_x0 <= cx <= exc_x1`` accepts, so it would have
    been excluded. We pick a slightly off-boundary case so the bug shows.

    Concrete setup that makes the bug visible:
    - Eye exclude center (100, 100) half-side 50 -> square [50, 150].
    - Sharp patch placed at [128, 192]x[128, 192] — completely inside one
      tile whose center is (160, 160), outside [50, 150]. So tile-center
      rule keeps the tile. Bbox-overlap rule: tile [128, 192] vs square
      [50, 150] — they intersect (128 < 150 and 192 > 50), so the new
      rule drops it.
    """
    rng = np.random.default_rng(0)
    gray = np.full((256, 256), 128, dtype=np.uint8)
    # Place a noisy 64x64 patch in tile (2, 2) (covering rows/cols 128..192).
    gray[128:192, 128:192] = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)

    # With bbox-overlap exclusion, this noisy tile must be dropped, leaving
    # only constant-grey tiles with VoL ~= 0.
    p95_excluded = global_p95_sharpness(
        gray,
        tile=64,
        exclude_center=(100, 100),
        exclude_half_side=50,
    )
    # Without any exclusion, the noisy tile contaminates the 95th percentile.
    p95_no_excl = global_p95_sharpness(gray, tile=64)

    assert p95_no_excl > 1000.0, p95_no_excl
    # New rule: the noisy tile itself is excluded. Adjacent tiles see only
    # Laplacian-kernel bleed at the patch boundary, so p95 drops by orders
    # of magnitude vs the unexcluded case.
    assert p95_excluded < p95_no_excl / 100, (
        f"bbox-overlap exclusion should drop the contaminating tile, got "
        f"p95_excluded={p95_excluded}, p95_no_excl={p95_no_excl}"
    )
    # And the old "tile-center inside" rule would have kept this noisy tile
    # entirely (since its center (160,160) is outside [50,150]), so the
    # excluded p95 under the old rule would be roughly the same as the
    # no-exclusion p95. We assert the new rule does much better than that.
    assert p95_excluded < 1000.0, p95_excluded
