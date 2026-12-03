"""
Autonomous Alveolar Recruitment Maneuver (ARM) & Decremental PEEP Titration Engine.
"""

from typing import Dict, List, Optional, Tuple
from .types import (
    AlarmEvent,
    AlarmSeverity,
    AlarmType,
    BreathMetrics,
    RecruitmentPhase,
    RecruitmentState,
    VentilatorSettings,
)


class AlveolarRecruitmentController:
    """
    Executes protocolized Open-Lung Alveolar Recruitment Maneuvers (ARM):
      1. Baseline Assessment
      2. Incremental Step-Wise PEEP Ramp (Overcomes opening threshold P_open)
      3. Maximum Recruitment Hold
      4. Decremental PEEP Titration (Maps lung compliance vs PEEP curve)
      5. Identification of Closing Pressure Inflection Point
      6. Re-recruitment burst and setting Optimal PEEP (Closing + 2 cmH2O)
    """

    def __init__(
        self,
        peep_start_cmh2o: float = 10.0,
        peep_max_cmh2o: float = 24.0,
        peep_step_cmh2o: float = 2.0,
        breaths_per_step: int = 2,
        p_plat_safety_limit: float = 38.0,
    ):
        self.peep_start = peep_start_cmh2o
        self.peep_max = peep_max_cmh2o
        self.peep_step = peep_step_cmh2o
        self.breaths_per_step = breaths_per_step
        self.p_plat_safety_limit = p_plat_safety_limit

        self.state = RecruitmentState(
            phase=RecruitmentPhase.BASELINE,
            current_step=0,
            current_target_peep_cmh2o=peep_start_cmh2o,
        )
        self.step_breath_counter = 0
        self.alarms: List[AlarmEvent] = []
        self.best_compliance = 0.0
        self.best_peep = peep_start_cmh2o
        self.derecruitment_peep: Optional[float] = None

    def step(
        self,
        metrics: BreathMetrics,
        settings: VentilatorSettings,
    ) -> Tuple[VentilatorSettings, RecruitmentState, Optional[AlarmEvent]]:
        """
        Process the latest breath metrics and transition recruitment state.
        Modifies settings.peep_cmh2o accordingly.
        """
        alarm: Optional[AlarmEvent] = None

        # Safety checks: Barotrauma & excessive plateau pressure
        if metrics.p_plat_cmh2o >= self.p_plat_safety_limit:
            alarm = AlarmEvent(
                timestamp_s=metrics.timestamp_s,
                alarm_type=AlarmType.BAROTRAUMA_RISK,
                severity=AlarmSeverity.CRITICAL,
                message=f"Plateau pressure {metrics.p_plat_cmh2o} cmH2O exceeded safety limit {self.p_plat_safety_limit}",
                value=metrics.p_plat_cmh2o,
                threshold=self.p_plat_safety_limit,
            )
            self.state.phase = RecruitmentPhase.ABORTED
            self.state.abort_reason = "Plateau pressure safety breach"
            settings.peep_cmh2o = max(8.0, settings.peep_cmh2o - 4.0)
            return settings, self.state, alarm

        self.step_breath_counter += 1

        # ==================== PHASE 1: BASELINE ====================
        if self.state.phase == RecruitmentPhase.BASELINE:
            if self.step_breath_counter >= 2:
                self.state.phase = RecruitmentPhase.RAMP_UP
                self.state.current_target_peep_cmh2o = self.peep_start + self.peep_step
                self.step_breath_counter = 0
                settings.peep_cmh2o = self.state.current_target_peep_cmh2o

        # ==================== PHASE 2: RAMP_UP ====================
        elif self.state.phase == RecruitmentPhase.RAMP_UP:
            if self.step_breath_counter >= self.breaths_per_step:
                self.step_breath_counter = 0
                if settings.peep_cmh2o + self.peep_step <= self.peep_max:
                    settings.peep_cmh2o += self.peep_step
                    self.state.current_target_peep_cmh2o = settings.peep_cmh2o
                else:
                    self.state.phase = RecruitmentPhase.HOLD_MAX
                    self.state.max_peep_reached = settings.peep_cmh2o

        # ==================== PHASE 3: HOLD_MAX ====================
        elif self.state.phase == RecruitmentPhase.HOLD_MAX:
            if self.step_breath_counter >= 3:
                self.state.phase = RecruitmentPhase.DECREMENTAL_TITRATION
                self.step_breath_counter = 0
                # Begin step-down
                settings.peep_cmh2o -= self.peep_step
                self.state.current_target_peep_cmh2o = settings.peep_cmh2o

        # ==================== PHASE 4: DECREMENTAL TITRATION ====================
        elif self.state.phase == RecruitmentPhase.DECREMENTAL_TITRATION:
            # Record compliance at current PEEP step after settling
            if self.step_breath_counter >= self.breaths_per_step:
                current_c = metrics.static_compliance_ml_cmh2o
                current_peep = settings.peep_cmh2o

                point = {
                    "peep_cmh2o": current_peep,
                    "compliance_ml_cmh2o": current_c,
                    "driving_pressure_cmh2o": metrics.driving_pressure_cmh2o,
                    "recruited_fraction": metrics.recruited_fraction,
                }
                self.state.titration_points.append(point)

                if current_c > self.best_compliance:
                    self.best_compliance = current_c
                    self.best_peep = current_peep
                    self.state.best_compliance_recorded = self.best_compliance

                # Detect Derecruitment Inflection Point:
                # If compliance drops by more than 8% from peak during titration
                compliance_drop_ratio = (
                    (self.best_compliance - current_c) / self.best_compliance
                    if self.best_compliance > 0
                    else 0.0
                )

                if compliance_drop_ratio > 0.08 and current_peep < self.best_peep:
                    # Derecruitment has begun! Closing pressure identified
                    self.derecruitment_peep = current_peep
                    self.state.optimal_peep_cmh2o = round(self.best_peep, 1)
                    self.state.phase = RecruitmentPhase.OPTIMAL_PEEP_SET
                    self.step_breath_counter = 0
                    # Brief re-recruitment step to reopen atelectatic units before setting optimal
                    settings.peep_cmh2o = min(self.state.max_peep_reached, self.best_peep + 4.0)
                elif settings.peep_cmh2o - self.peep_step >= 6.0:
                    settings.peep_cmh2o -= self.peep_step
                    self.state.current_target_peep_cmh2o = settings.peep_cmh2o
                    self.step_breath_counter = 0
                else:
                    # Lowest PEEP reached without steep drop
                    self.state.optimal_peep_cmh2o = round(self.best_peep, 1)
                    self.state.phase = RecruitmentPhase.OPTIMAL_PEEP_SET
                    self.step_breath_counter = 0
                    settings.peep_cmh2o = self.state.optimal_peep_cmh2o

        # ==================== PHASE 5: OPTIMAL PEEP SET ====================
        elif self.state.phase == RecruitmentPhase.OPTIMAL_PEEP_SET:
            # After 1 breath re-opening burst, set permanent optimal PEEP
            if self.state.optimal_peep_cmh2o is not None:
                settings.peep_cmh2o = self.state.optimal_peep_cmh2o
            self.state.phase = RecruitmentPhase.COMPLETED

        return settings, self.state, alarm
