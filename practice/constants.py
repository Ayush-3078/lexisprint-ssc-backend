from __future__ import annotations

TRACK_SYNONYMS = "synonyms"
TRACK_ANTONYMS = "antonyms"
TRACK_OWS = "ows"
TRACK_IDIOMS = "idioms"
TRACK_DAILY = "daily"
VALID_TRACKS = (TRACK_SYNONYMS, TRACK_ANTONYMS, TRACK_OWS, TRACK_IDIOMS)
VALID_NEXT_TRACKS = (*VALID_TRACKS, TRACK_DAILY)

MAX_TIME_MS = 120_000
MAX_MASTERY_LEVEL = 4
MISTAKE_BANK_EXIT_STREAK = 3
MASTERY_PROMOTION_STREAKS = frozenset({2, 4, 6})

DEFAULT_BATCH_COUNT = 5
MAX_BATCH_COUNT = 10

# Adaptive selection weights (redistributed proportionally when any bucket is empty)
BUCKET_WEIGHTS = (
    ("mistake_bank", 0.40),
    ("unseen", 0.25),
    ("low_mastery", 0.25),
    ("mastered", 0.10),
)

MIN_POOL_SIZE = 4
ACCURACY_WINDOW = 200
PRUNE_UNANSWERED_HOURS = 24

# XP, session combo, and level curve constants
XP_CORRECT = 10
XP_MISTAKE_BANK_CORRECT = 15
XP_COMBO_STEP = 2
XP_COMBO_CAP = 10
XP_WRONG = 2
COMBO_WINDOW_MINUTES = 5
LEVEL_CURVE_MULTIPLIER = 100
LEVEL_CURVE_EXPONENT = 1.5


def cumulative_xp_for_level(level: int) -> int:
    """Cumulative XP required to reach `level`: round(100 * n^1.5) for n >= 1."""
    if level <= 0:
        return 0
    return round(LEVEL_CURVE_MULTIPLIER * (level ** LEVEL_CURVE_EXPONENT))


def compute_level_info(xp_total: int) -> dict[str, int]:
    """Compute level, xp_into_level, and xp_for_next_level from cumulative XP."""
    safe_xp = max(0, int(xp_total))
    level = 0
    while cumulative_xp_for_level(level + 1) <= safe_xp:
        level += 1

    current_floor = cumulative_xp_for_level(level)
    next_threshold = cumulative_xp_for_level(level + 1)
    return {
        "level": level,
        "xp_into_level": safe_xp - current_floor,
        "xp_for_next_level": next_threshold - current_floor,
        "next_level_threshold": next_threshold,
        "xp_to_next_level": next_threshold - safe_xp,
    }
