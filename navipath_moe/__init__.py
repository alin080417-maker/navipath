"""NaviPath-CL: continual, budgeted navigation for WSI classification."""

from .device import get_device, setup_mps
from .routers import MicroRouterV0, top_k_select, summary_feats
from .continual_agent import (
    NavigationSkillBank, ContextGate, ContinualWSINavigationAgent,
)
from .sequential_observation import (
    ObserveConfig, ObservationState, ObservationResult,
    SequentialBudgetedObserver, ContinualSequentialNavigationAgent,
)

__all__ = [
    "get_device", "setup_mps",
    "MicroRouterV0", "top_k_select", "summary_feats",
    "NavigationSkillBank", "ContextGate", "ContinualWSINavigationAgent",
    "ObserveConfig", "ObservationState", "ObservationResult",
    "SequentialBudgetedObserver", "ContinualSequentialNavigationAgent",
]
