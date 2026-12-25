"""Cache identity of window_review.py and toolkit.py, checked in CPU tests."""

REVIEW_SOURCE_SHA256 = "c15ffdd7e5e83250b4781be8823b4471864f06c65e40e65127f6686d98cf451b"

# 2.0.5 only defers CUDA setup. Keep 2.0.4 window locks and reroll history
# for this exact source revision. Future changes invalidate them by default.
REVIEW_IMPLEMENTATION = (
    "d75e3026a76ef7df4dc41e8de994192585cf5c5ca94ad4205d6d35bfd54a5b89"
    if REVIEW_SOURCE_SHA256 == "c15ffdd7e5e83250b4781be8823b4471864f06c65e40e65127f6686d98cf451b"
    else REVIEW_SOURCE_SHA256
)
