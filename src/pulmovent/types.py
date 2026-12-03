"""
PulmoVent Core Types & Data Contracts.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AlarmSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class AlarmType(str, Enum):
    BAROTRAUMA_RISK = "BAROTRAUMA_RISK"
    VOLUTRAUMA_RISK = "VOLUTRAUMA_RISK"
    ATELECTRAUMA_RISK = "ATELECTRAUMA_RISK"
    HIGH_MECHANICAL_POWER = "HIGH_MECHANICAL_POWER"
    DYSSYNCHRONY_DETECTED = "DYSSYNCHRONY_DETECTED"
    EXCESSIVE_DRIVING_PRESSURE = "EXCESSIVE_DRIVING_PRESSURE"
    HYPOXEMIA_RISK = "HYPOXEMIA_RISK"


class RecruitmentPhase(str, Enum):
    BASELINE = "BASELINE"
    RAMP_UP = "RAMP_UP"
    HOLD_MAX = "HOLD_MAX"
    DECREMENTAL_TITRATION = "DECREMENTAL_TITRATION"
    OPTIMAL_PEEP_SET = "OPTIMAL_PEEP_SET"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


@dataclass
class VentilatorSettings:
    mode: str = "PRVC"  # Pressure-Regulated Volume Control
    tidal_volume_target_ml: float = 420.0  # 6 ml/kg PBW for 70 kg
    respiratory_rate_bpm: float = 18.0
    peep_cmh2o: float = 10.0
    fio2: float = 0.40
    i_e_ratio: float = 0.5  # 1:2 ratio
    inspiratory_pause_s: float = 0.3
    pip_limit_cmh2o: float = 38.0
    p_plat_limit_cmh2o: float = 30.0
    driving_pressure_limit_cmh2o: float = 14.0
    mechanical_power_limit_j_min: float = 17.0

    @property
    def cycle_duration_s(self) -> float:
        return 60.0 / self.respiratory_rate_bpm

    @property
    def t_insp_s(self) -> float:
        # Total cycle * (I / (I + E))
        # i_e_ratio = I / E. If i_e_ratio = 0.5, I = 1, E = 2 => fraction = 0.5 / 1.5 = 1/3
        return self.cycle_duration_s * (self.i_e_ratio / (1.0 + self.i_e_ratio))

    @property
    def t_exp_s(self) -> float:
        return self.cycle_duration_s - self.t_insp_s


@dataclass
class PatientState:
    predicted_body_weight_kg: float = 70.0
    raw_airway_resistance: float = 12.0  # cmH2O / (L/s)
    static_compliance_max: float = 65.0  # ml / cmH2O (healthy potential)
    baseline_compliance: float = 24.0  # ml / cmH2O (severe ARDS collapsed state)
    recruited_fraction: float = 0.35  # fraction of open alveoli [0, 1]
    p_open_mean_cmh2o: float = 26.0  # Mean alveolar opening pressure
    p_open_spread_cmh2o: float = 4.0  # Opening pressure dispersion
    p_close_mean_cmh2o: float = 13.0  # Mean alveolar closing/derecruitment pressure
    p_close_spread_cmh2o: float = 3.0  # Closing pressure dispersion
    shunt_fraction: float = 0.38  # Qs/Qt
    pao2_fio2_ratio: float = 145.0  # Moderate ARDS


@dataclass
class BreathMetrics:
    breath_id: int
    timestamp_s: float
    v_t_delivered_ml: float
    p_peak_cmh2o: float
    p_plat_cmh2o: float
    peep_measured_cmh2o: float
    driving_pressure_cmh2o: float
    dynamic_compliance_ml_cmh2o: float
    static_compliance_ml_cmh2o: float
    airway_resistance_cmh2o_s_l: float
    mechanical_power_j_min: float
    vili_risk_category: str  # "LOW", "MODERATE", "CRITICAL"
    auto_peep_cmh2o: float = 0.0
    recruited_fraction: float = 0.0


@dataclass
class RecruitmentState:
    phase: RecruitmentPhase = RecruitmentPhase.BASELINE
    current_step: int = 0
    current_target_peep_cmh2o: float = 10.0
    optimal_peep_cmh2o: Optional[float] = None
    titration_points: List[Dict[str, float]] = field(default_factory=list)
    max_peep_reached: float = 0.0
    best_compliance_recorded: float = 0.0
    abort_reason: Optional[str] = None


@dataclass
class AlarmEvent:
    timestamp_s: float
    alarm_type: AlarmType
    severity: AlarmSeverity
    message: str
    value: float
    threshold: float
