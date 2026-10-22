"""Real-photo scenes we may use (Lev, 2026-10-22; starter-kit PR 9).

Only the real photos sample_00000-00029 may be used for fitting, tuning, validation or scoring. sample_00030-00059
are the withheld evaluation set: never read their real photos, never score on them, never pick settings with them.
"""
ALLOWED_REAL = [f"sample_{i:05d}" for i in range(30)]


def allowed(stem):
    """True for a scene whose real photo we may use."""
    return int(stem[-5:]) < 30
