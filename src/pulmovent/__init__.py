"""
PulmoVent: Closed-Loop Alveolar Recruitment & Protective Mechanical Ventilation Engine.

Autonomous lung-protective ventilation, decremental PEEP titration, non-linear
respiratory mechanics estimation, and patient-ventilator asynchrony mitigation.
"""

__version__ = "0.1.0"

from .types import (
    VentilatorSettings,
    PatientState,
    BreathMetrics,
    RecruitmentState,
    AlarmSeverity,
    AlarmEvent,
)
from .mechanics import TwoCompartmentLungModel
from .estimator import RecursiveLeastSquaresEstimator
from .recruitment import AlveolarRecruitmentController, RecruitmentPhase
from .controller import ClosedLoopVentilationController
from .asynchrony import AsynchronyDetector, AsynchronyType

__all__ = [
    "__version__",
    "VentilatorSettings",
    "PatientState",
    "BreathMetrics",
    "RecruitmentState",
    "AlarmSeverity",
    "AlarmEvent",
    "TwoCompartmentLungModel",
    "RecursiveLeastSquaresEstimator",
    "AlveolarRecruitmentController",
    "RecruitmentPhase",
    "ClosedLoopVentilationController",
    "AsynchronyDetector",
    "AsynchronyType",
]
