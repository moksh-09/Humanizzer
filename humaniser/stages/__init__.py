from humaniser.stages.common import StageResult
from humaniser.stages.e1_ai_tells import run_ai_tell_removal
from humaniser.stages.e2_coherence import run_coherence_stage
from humaniser.stages.s1_hedging import run_hedging_stage
from humaniser.stages.s2_pointing_out import run_pointing_out_stage
from humaniser.stages.s3_varied_openers import run_varied_openers_stage
from humaniser.stages.s4_length_variation import run_length_variation_stage
from humaniser.stages.s_paragraph_synthesis import run_paragraph_synthesis_stage

__all__ = [
    "StageResult",
    "run_ai_tell_removal",
    "run_paragraph_synthesis_stage",
    "run_hedging_stage",
    "run_pointing_out_stage",
    "run_varied_openers_stage",
    "run_length_variation_stage",
    "run_coherence_stage",
]
