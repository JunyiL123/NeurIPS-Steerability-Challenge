"""Custom controls of the submission. Importing this package registers them with the toolkit.

The evaluator (and `check-submission`) imports `controls/` before loading any bundle, so each
control must register itself here with `register_method`.
"""
from steerability.algorithms.core.registry import register_method

from .psr import PromptSteeringReplacement, PromptSteeringReplacementArgs

register_method("state", "prompt_steering_replacement", PromptSteeringReplacement,
                PromptSteeringReplacementArgs)

__all__ = ["PromptSteeringReplacement", "PromptSteeringReplacementArgs"]
