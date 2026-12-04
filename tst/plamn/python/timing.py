"""timing tolerances: wall times on CI's shared runners (jobs side by side, ranks oversubscribed)
are noisier than on a quiet machine, so a timing test's bounds widen by timing_slack() there"""

import os


def timing_slack():
    """the factor a timing test widens its bounds by: PLAMN_TIMING_SLACK if set, else 2 on CI
    (GitHub sets CI), else 1. Upper bounds multiply by it, lower bounds divide."""
    if "PLAMN_TIMING_SLACK" in os.environ:
        return float(os.environ["PLAMN_TIMING_SLACK"])
    return 2.0 if os.environ.get("CI") else 1.0
