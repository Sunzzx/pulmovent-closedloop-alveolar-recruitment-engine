"""
Real-Time Patient-Ventilator Asynchrony (PVA) & Dyssynchrony Detection Engine.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class AsynchronyType(str, Enum):
    NONE = "NONE"
    DOUBLE_TRIGGERING = "DOUBLE_TRIGGERING"
    INEFFECTIVE_EFFORT = "INEFFECTIVE_EFFORT"
    PREMATURE_CYCLING = "PREMATURE_CYCLING"
    AUTO_PEEP_AIR_TRAPPING = "AUTO_PEEP_AIR_TRAPPING"
    REVERSE_TRIGGERING = "REVERSE_TRIGGERING"


@dataclass
class AsynchronyEvent:
    asynchrony_type: AsynchronyType
    severity: str  # "MILD", "MODERATE", "SEVERE"
    confidence: float  # [0.0, 1.0]
    description: str
    timestamp_s: float
    metric_value: float


class AsynchronyDetector:
    """
    Analyzes high-frequency continuous airway pressure and flow waveforms
    to identify patient-ventilator dyssynchrony events and air-trapping auto-PEEP.
    """

    def __init__(self, sample_rate_hz: float = 200.0):
        self.sample_rate_hz = sample_rate_hz
        self.detected_events: List[AsynchronyEvent] = []
        self.total_breaths_analyzed = 0
        self.asynchrony_index_pct = 0.0

    def analyze_breath(
        self,
        time_s: List[float],
        pressure_cmh2o: List[float],
        flow_l_s: List[float],
        volume_ml: List[float],
        peep_set: float,
        target_vt_ml: float,
    ) -> List[AsynchronyEvent]:
        """
        Inspect waveform morphology of a breath cycle for specific dyssynchrony patterns.
        """
        events: List[AsynchronyEvent] = []
        self.total_breaths_analyzed += 1
        n = len(time_s)
        if n < 20:
            return events

        # 1. End-Expiratory Flow Check (Auto-PEEP / Dynamic Hyperinflation)
        # Flow at the final 10% of expiration should be close to 0 L/s
        end_window = max(5, int(n * 0.08))
        end_flow = abs(sum(flow_l_s[-end_window:]) / end_window)
        if end_flow > 0.08:
            events.append(
                AsynchronyEvent(
                    asynchrony_type=AsynchronyType.AUTO_PEEP_AIR_TRAPPING,
                    severity="MODERATE" if end_flow < 0.2 else "SEVERE",
                    confidence=min(1.0, end_flow / 0.15),
                    description=f"Incomplete expiration: end-expiratory flow is {round(end_flow, 3)} L/s (> 0.08 L/s)",
                    timestamp_s=time_s[-1],
                    metric_value=round(end_flow, 3),
                )
            )

        # 2. Expiratory Ineffective Inspiratory Effort
        # Sudden positive deflection in flow or drop in pressure during the expiratory phase
        expiratory_start_idx = int(n * 0.4)
        for i in range(expiratory_start_idx, n - 10):
            # Check for negative pressure dip below PEEP with positive flow blip
            p_dip = peep_set - pressure_cmh2o[i]
            d_flow = flow_l_s[i] - flow_l_s[i - 1]
            if p_dip > 1.8 and d_flow > 0.12:
                events.append(
                    AsynchronyEvent(
                        asynchrony_type=AsynchronyType.INEFFECTIVE_EFFORT,
                        severity="MODERATE",
                        confidence=0.88,
                        description=f"Ineffective patient effort during expiration: pressure dip of {round(p_dip, 2)} cmH2O",
                        timestamp_s=time_s[i],
                        metric_value=round(p_dip, 2),
                    )
                )
                break

        # 3. Double Triggering / Breath Stacking
        # Delivered volume exceeds target volume by > 50% due to dual inspiration without expiration
        max_vol = max(volume_ml)
        if max_vol > target_vt_ml * 1.55:
            events.append(
                AsynchronyEvent(
                    asynchrony_type=AsynchronyType.DOUBLE_TRIGGERING,
                    severity="SEVERE",
                    confidence=0.95,
                    description=f"Breath stacking detected: delivered volume {round(max_vol, 1)} ml exceeds 155% of target {target_vt_ml} ml",
                    timestamp_s=time_s[0],
                    metric_value=round(max_vol, 1),
                )
            )

        self.detected_events.extend(events)
        async_breaths = sum(1 for e in self.detected_events if e.asynchrony_type != AsynchronyType.NONE)
        self.asynchrony_index_pct = round(
            (async_breaths / max(1, self.total_breaths_analyzed)) * 100.0,
            1,
        )
        return events
