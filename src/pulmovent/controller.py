"""
Closed-Loop ARDS Protective Mechanical Ventilation Controller with Adaptive Safety Envelopes.
"""

from typing import List, Optional, Tuple
from .types import (
    AlarmEvent,
    AlarmSeverity,
    AlarmType,
    BreathMetrics,
    PatientState,
    VentilatorSettings,
)


class ClosedLoopVentilationController:
    """
    Closed-loop servo-controller implementing ARDSNet protective ventilation protocol,
    driving pressure limitation (Delta P <= 14 cmH2O), plateau pressure clamping (Pplat <= 30 cmH2O),
    and Mechanical Power minimization (MP <= 17 J/min) with permissive hypercapnia compensation.
    """

    def __init__(
        self,
        patient: PatientState,
        settings: Optional[VentilatorSettings] = None,
        target_ml_per_kg_pbw: float = 6.0,
        min_ml_per_kg_pbw: float = 4.0,
        max_ml_per_kg_pbw: float = 8.0,
    ):
        self.patient = patient
        self.settings = settings or VentilatorSettings()
        self.target_ml_per_kg = target_ml_per_kg_pbw
        self.min_ml_per_kg = min_ml_per_kg_pbw
        self.max_ml_per_kg = max_ml_per_kg_pbw

        # Set baseline target volume according to predicted body weight (PBW)
        self.settings.tidal_volume_target_ml = round(
            self.patient.predicted_body_weight_kg * self.target_ml_per_kg,
            1,
        )
        self.alarms_active: List[AlarmEvent] = []
        self.target_minute_ventilation_l_min = (
            (self.settings.tidal_volume_target_ml / 1000.0)
            * self.settings.respiratory_rate_bpm
        )

    def step(self, metrics: BreathMetrics) -> Tuple[VentilatorSettings, List[AlarmEvent]]:
        """
        Evaluate the latest breath cycle against safety envelopes and update ventilator parameters.
        """
        self.alarms_active.clear()
        pbw = self.patient.predicted_body_weight_kg
        current_vt_ml = self.settings.tidal_volume_target_ml
        current_rr = self.settings.respiratory_rate_bpm

        # 1. Driving Pressure Guard (Delta P = Pplat - PEEP <= 14 cmH2O)
        if metrics.driving_pressure_cmh2o > self.settings.driving_pressure_limit_cmh2o:
            severity = (
                AlarmSeverity.CRITICAL
                if metrics.driving_pressure_cmh2o > 16.0
                else AlarmSeverity.WARNING
            )
            self.alarms_active.append(
                AlarmEvent(
                    timestamp_s=metrics.timestamp_s,
                    alarm_type=AlarmType.EXCESSIVE_DRIVING_PRESSURE,
                    severity=severity,
                    message=f"Driving pressure {metrics.driving_pressure_cmh2o} cmH2O exceeds threshold {self.settings.driving_pressure_limit_cmh2o}",
                    value=metrics.driving_pressure_cmh2o,
                    threshold=self.settings.driving_pressure_limit_cmh2o,
                )
            )
            # Reduce tidal volume towards min limit (e.g., 4.0 ml/kg)
            min_vt = pbw * self.min_ml_per_kg
            reduction_ml = max(10.0, (metrics.driving_pressure_cmh2o - self.settings.driving_pressure_limit_cmh2o) * 15.0)
            new_vt = max(min_vt, current_vt_ml - reduction_ml)
            self.settings.tidal_volume_target_ml = round(new_vt, 1)

            # Compensate respiratory rate to maintain minute ventilation (within 35 bpm cap)
            if new_vt < current_vt_ml:
                needed_rr = (self.target_minute_ventilation_l_min / (new_vt / 1000.0))
                self.settings.respiratory_rate_bpm = min(35.0, max(12.0, round(needed_rr, 1)))

        # 2. Plateau Pressure Guard (Pplat <= 30 cmH2O)
        if metrics.p_plat_cmh2o > self.settings.p_plat_limit_cmh2o:
            self.alarms_active.append(
                AlarmEvent(
                    timestamp_s=metrics.timestamp_s,
                    alarm_type=AlarmType.BAROTRAUMA_RISK,
                    severity=AlarmSeverity.CRITICAL,
                    message=f"Plateau pressure {metrics.p_plat_cmh2o} cmH2O exceeds safe ceiling {self.settings.p_plat_limit_cmh2o}",
                    value=metrics.p_plat_cmh2o,
                    threshold=self.settings.p_plat_limit_cmh2o,
                )
            )
            min_vt = pbw * self.min_ml_per_kg
            new_vt = max(min_vt, current_vt_ml - 25.0)
            self.settings.tidal_volume_target_ml = round(new_vt, 1)

        # 3. Mechanical Power Guard (MP <= 17 J/min)
        if metrics.mechanical_power_j_min > self.settings.mechanical_power_limit_j_min:
            self.alarms_active.append(
                AlarmEvent(
                    timestamp_s=metrics.timestamp_s,
                    alarm_type=AlarmType.HIGH_MECHANICAL_POWER,
                    severity=AlarmSeverity.WARNING,
                    message=f"Mechanical Power {metrics.mechanical_power_j_min} J/min poses VILI danger (> {self.settings.mechanical_power_limit_j_min})",
                    value=metrics.mechanical_power_j_min,
                    threshold=self.settings.mechanical_power_limit_j_min,
                )
            )
            # Step down respiratory rate to reduce mechanical power dissipation
            if self.settings.respiratory_rate_bpm > 13.0:
                self.settings.respiratory_rate_bpm = max(12.0, self.settings.respiratory_rate_bpm - 1.5)

        # 4. Safe Recovery / Weaning Step
        # If parameters are well within safe bounds, gently restore target 6 ml/kg PBW
        ideal_target_vt = pbw * self.target_ml_per_kg
        if (
            metrics.driving_pressure_cmh2o < 11.5
            and metrics.p_plat_cmh2o < 26.0
            and metrics.mechanical_power_j_min < 12.0
            and current_vt_ml < ideal_target_vt
        ):
            self.settings.tidal_volume_target_ml = min(
                ideal_target_vt,
                round(current_vt_ml + 10.0, 1),
            )
            needed_rr = self.target_minute_ventilation_l_min / (self.settings.tidal_volume_target_ml / 1000.0)
            self.settings.respiratory_rate_bpm = min(30.0, max(12.0, round(needed_rr, 1)))

        return self.settings, list(self.alarms_active)
