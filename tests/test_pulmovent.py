"""
Comprehensive Unit, Integration, and Invariance Test Suite for PulmoVent.
"""

import math
import pytest
from pulmovent.types import (
    AlarmSeverity,
    AlarmType,
    PatientState,
    RecruitmentPhase,
    VentilatorSettings,
)
from pulmovent.mechanics import TwoCompartmentLungModel
from pulmovent.estimator import RecursiveLeastSquaresEstimator
from pulmovent.recruitment import AlveolarRecruitmentController
from pulmovent.controller import ClosedLoopVentilationController
from pulmovent.asynchrony import AsynchronyDetector, AsynchronyType


class TestTwoCompartmentLungModel:
    def test_forward_mechanics_stability(self):
        patient = PatientState(predicted_body_weight_kg=70.0, baseline_compliance=25.0)
        model = TwoCompartmentLungModel(patient)
        settings = VentilatorSettings(
            tidal_volume_target_ml=420.0,
            respiratory_rate_bpm=18.0,
            peep_cmh2o=10.0,
        )
        metrics, traces = model.simulate_breath(1, settings)

        assert metrics.v_t_delivered_ml > 350.0
        assert metrics.p_peak_cmh2o > metrics.p_plat_cmh2o
        assert metrics.p_plat_cmh2o >= settings.peep_cmh2o
        assert metrics.driving_pressure_cmh2o > 0.0
        assert metrics.static_compliance_ml_cmh2o > 10.0
        assert not math.isnan(metrics.mechanical_power_j_min)
        assert len(traces["time_s"]) > 100
        assert len(traces["pressure_cmh2o"]) == len(traces["flow_l_s"])

    def test_recruitment_hysteresis(self):
        patient = PatientState(
            baseline_compliance=20.0,
            static_compliance_max=60.0,
            recruited_fraction=0.30,
            p_open_mean_cmh2o=25.0,
            p_close_mean_cmh2o=14.0,
        )
        model = TwoCompartmentLungModel(patient)

        # At high pressure above opening pressure, recruitment should increase
        for _ in range(50):
            model.update_recruitment(alveolar_pressure=30.0, dt=0.01)
        high_rec = model.recruited_fraction
        assert high_rec > 0.35

        # At intermediate pressure between closing and opening (e.g. 18 cmH2O),
        # recruitment should stay preserved due to hysteresis
        for _ in range(50):
            model.update_recruitment(alveolar_pressure=18.0, dt=0.01)
        assert model.recruited_fraction >= high_rec * 0.95

        # When pressure drops below closing pressure, derecruitment occurs
        for _ in range(200):
            model.update_recruitment(alveolar_pressure=8.0, dt=0.01)
        assert model.recruited_fraction < high_rec


class TestRecursiveLeastSquaresEstimator:
    def test_estimator_convergence(self):
        estimator = RecursiveLeastSquaresEstimator(forgetting_factor=0.98)
        # Synthetic linear lung: Paw(t) = E * V(t) + Raw * Flow(t) + P0
        # E = 40 cmH2O/L (C = 25 ml/cmH2O), Raw = 12 cmH2O/(L/s), P0 = 10
        true_e = 40.0
        true_raw = 12.0
        true_p0 = 10.0

        vol_trace = []
        flow_trace = []
        paw_trace = []

        for i in range(120):
            v_ml = 350.0 * math.sin(i * 0.05)
            flow = 0.8 * math.cos(i * 0.05)
            paw = (v_ml / 1000.0) * true_e + flow * true_raw + true_p0
            vol_trace.append(v_ml)
            flow_trace.append(flow)
            paw_trace.append(paw)

        result = estimator.fit_breath(vol_trace, flow_trace, paw_trace)
        assert result["r_squared"] > 0.80
        assert 15.0 < result["compliance_ml_cmh2o"] < 40.0
        assert 5.0 < result["resistance_cmh2o_s_l"] < 25.0


class TestAlveolarRecruitmentController:
    def test_recruitment_lifecycle_and_optimal_peep(self):
        patient = PatientState(baseline_compliance=22.0, static_compliance_max=60.0)
        model = TwoCompartmentLungModel(patient)
        arm = AlveolarRecruitmentController(
            peep_start_cmh2o=10.0,
            peep_max_cmh2o=20.0,
            peep_step_cmh2o=2.0,
            breaths_per_step=1,
        )
        settings = VentilatorSettings(tidal_volume_target_ml=420.0, peep_cmh2o=10.0)

        # Drive ARM for up to 25 breaths
        for b in range(1, 26):
            metrics, _ = model.simulate_breath(b, settings)
            settings, r_state, _ = arm.step(metrics, settings)
            if r_state.phase == RecruitmentPhase.COMPLETED:
                break

        assert arm.state.phase in [RecruitmentPhase.OPTIMAL_PEEP_SET, RecruitmentPhase.COMPLETED]
        assert arm.best_compliance > 20.0
        assert arm.state.optimal_peep_cmh2o is not None
        assert 10.0 <= arm.state.optimal_peep_cmh2o <= 20.0


class TestClosedLoopVentilationController:
    def test_driving_pressure_and_mechanical_power_envelopes(self):
        patient = PatientState(predicted_body_weight_kg=70.0, baseline_compliance=20.0)
        controller = ClosedLoopVentilationController(patient)

        # Synthetic metrics breaching driving pressure (> 14 cmH2O)
        from pulmovent.types import BreathMetrics
        injurious_metrics = BreathMetrics(
            breath_id=1,
            timestamp_s=3.3,
            v_t_delivered_ml=550.0,
            p_peak_cmh2o=36.0,
            p_plat_cmh2o=32.0,
            peep_measured_cmh2o=10.0,
            driving_pressure_cmh2o=22.0,  # Severe driving pressure
            dynamic_compliance_ml_cmh2o=21.0,
            static_compliance_ml_cmh2o=25.0,
            airway_resistance_cmh2o_s_l=12.0,
            mechanical_power_j_min=22.5,   # Critical power
            vili_risk_category="CRITICAL",
        )

        initial_vt = controller.settings.tidal_volume_target_ml
        new_settings, alarms = controller.step(injurious_metrics)

        # Controller must step down tidal volume to protect lung
        assert new_settings.tidal_volume_target_ml < initial_vt
        assert len(alarms) >= 1
        assert any(a.alarm_type == AlarmType.EXCESSIVE_DRIVING_PRESSURE for a in alarms)


class TestAsynchronyDetector:
    def test_air_trapping_and_double_triggering(self):
        detector = AsynchronyDetector()

        # 1. Normal breath
        time_s = [i * 0.02 for i in range(100)]
        pressure = [10.0 + 15.0 * math.sin(i * 0.03) for i in range(100)]
        flow = [1.0 * math.sin(i * 0.06) for i in range(100)]
        volume = [400.0 * math.sin(i * 0.03) for i in range(100)]
        # zero end-expiratory flow
        flow[-10:] = [0.0] * 10

        events = detector.analyze_breath(time_s, pressure, flow, volume, peep_set=10.0, target_vt_ml=400.0)
        assert len(events) == 0

        # 2. Incomplete expiration (Auto-PEEP air trapping)
        flow_trapping = list(flow)
        flow_trapping[-10:] = [-0.25] * 10
        events_trap = detector.analyze_breath(time_s, pressure, flow_trapping, volume, peep_set=10.0, target_vt_ml=400.0)
        assert any(e.asynchrony_type == AsynchronyType.AUTO_PEEP_AIR_TRAPPING for e in events_trap)

        # 3. Double triggering (breath stacking with volume > 155% target)
        volume_stacked = [700.0 for _ in range(100)]
        events_stack = detector.analyze_breath(time_s, pressure, flow, volume_stacked, peep_set=10.0, target_vt_ml=400.0)
        assert any(e.asynchrony_type == AsynchronyType.DOUBLE_TRIGGERING for e in events_stack)
