from mani_skill.utils.registration import register_env
from .base_demolition import BaseDemolitionEnv


@register_env("Demolition-v1", max_episode_steps=200)
class DemolitionEnv(BaseDemolitionEnv):
    """
    PandaStick swings into a 3×3 wall of stacked bricks and knocks it down.
    All task logic is in BaseDemolitionEnv; this class exists so the env can
    be extended (e.g. different wall size, force threshold) by subclassing here
    rather than the base.
    """