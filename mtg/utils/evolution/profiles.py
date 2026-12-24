"""E4: make the missing Optimization feedback interface an explicit TODO."""
from dataclasses import dataclass

from .evaluation import freeze
from .feedback import FEEDBACK_TODO


@dataclass(frozen=True)
class CandidateProfiles:
    status: str
    profiles: tuple
    diagnostics: tuple


def propose_next_profiles(context, feedback) -> CandidateProfiles:
    """Do not propose parameters that Optimization cannot consume."""
    # TODO: Define the feedback interface before implementing profile generation.
    return CandidateProfiles("blocked_feedback_interface", (), (freeze(FEEDBACK_TODO),))
