"""
Agents module for the MARL housing market simulation.

This module provides baseline agents for validating the physics engine
before introducing RL-based agents.
"""

from .base import BaseAgent
from .dumb import RandomAgent, FixedPriceAgent, OccupancyRuleAgent

__all__ = [
    "BaseAgent",
    "RandomAgent",
    "FixedPriceAgent",
    "OccupancyRuleAgent",
]
