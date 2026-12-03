"""
Two-Compartment Non-Linear Viscoelastic Lung Mechanics Simulator with Hysteresis & Pendelluft.
"""

import math
from typing import Dict, List, Tuple
from .types import BreathMetrics, PatientState, VentilatorSettings


class TwoCompartmentLungModel:
    """
    Simulates a non-linear two-compartment lung with alveolar recruitment hysteresis,
    viscoelastic stress relaxation, pendelluft gas redistribution, and chest-wall mechanics.
    """

    def __init__(self, patient: PatientState):
        self.patient = patient
        self.recruited_fraction = patient.recruited_fraction
        self.v_comp1_ml = 0.0
        self.v_comp2_ml = 0.0
        self.total_volume_ml = 0.0
        self.k_open = 1.8  # recruitment rate s^-1
        self.k_close = 0.8  # derecruitment rate s^-1
        self.r_pendelluft = 8.0  # cmH2O / (L/s) between compartments
        self.v_tlc_ml = 4500.0  # Total lung capacity

    def _sigmoidal(self, pressure: float, mean_p: float, spread_p: float) -> float:
        arg = -(pressure - mean_p) / max(0.1, spread_p)
        arg = max(-20.0, min(20.0, arg))
        return 1.0 / (1.0 + math.exp(arg))

    def update_recruitment(self, alveolar_pressure: float, dt: float) -> float:
        """
        Update alveolar recruitment status using differential hysteresis dynamics.
        """
        f_open = self._sigmoidal(
            alveolar_pressure,
            self.patient.p_open_mean_cmh2o,
            self.patient.p_open_spread_cmh2o,
        )
        f_close = self._sigmoidal(
            alveolar_pressure,
            self.patient.p_close_mean_cmh2o,
            self.patient.p_close_spread_cmh2o,
        )

        if alveolar_pressure >= self.patient.p_close_mean_cmh2o:
            # Opening tendency
            delta_rec = self.k_open * max(0.0, f_open - self.recruited_fraction) * dt
        else:
            # Collapse / derecruitment tendency
            delta_rec = -self.k_close * max(0.0, self.recruited_fraction - f_close) * dt

        self.recruited_fraction = max(0.05, min(1.0, self.recruited_fraction + delta_rec))
        self.patient.recruited_fraction = self.recruited_fraction

        # Dynamic shunt fraction and PaO2/FiO2 ratio estimation
        base_shunt = 0.42
        self.patient.shunt_fraction = max(0.08, base_shunt * (1.0 - 0.75 * self.recruited_fraction))
        self.patient.pao2_fio2_ratio = max(60.0, 420.0 / (1.0 + 3.2 * self.patient.shunt_fraction))

        return self.recruited_fraction

    def compute_effective_compliance(self) -> float:
        """
        Compliance increases nonlinearly with alveolar recruitment.
        """
        base_c = self.patient.baseline_compliance
        max_c = self.patient.static_compliance_max
        rec = self.recruited_fraction
        # Sigmoidal-like transition from baseline to max
        c_eff = base_c + (max_c - base_c) * (rec ** 1.3)
        return max(10.0, c_eff)

    def simulate_breath(
        self,
        breath_id: int,
        settings: VentilatorSettings,
        timestamp_s: float = 0.0,
        dt: float = 0.005,
    ) -> Tuple[BreathMetrics, Dict[str, List[float]]]:
        """
        Forward numerical integration of a complete mechanical breath cycle.
        Returns computed BreathMetrics and continuous waveform traces.
        """
        t_cycle = settings.cycle_duration_s
        t_insp = settings.t_insp_s
        t_pause = min(settings.inspiratory_pause_s, t_insp * 0.4)
        t_active_insp = t_insp - t_pause
        t_exp = settings.t_exp_s

        num_steps = int(t_cycle / dt)
        time_trace: List[float] = []
        paw_trace: List[float] = []
        flow_trace: List[float] = []
        vol_trace: List[float] = []
        rec_trace: List[float] = []

        # Compartment parameters
        # Comp 1: Non-dependent, fast unit (55% baseline)
        # Comp 2: Dependent, slow recruitable unit (45% baseline)
        r_aw = self.patient.raw_airway_resistance
        target_vt_l = settings.tidal_volume_target_ml / 1000.0

        # Inspiratory constant flow rate (L/s) during active inspiration
        q_insp = target_vt_l / max(0.1, t_active_insp)

        v1_l = self.v_comp1_ml / 1000.0
        v2_l = self.v_comp2_ml / 1000.0

        p_plat = settings.peep_cmh2o
        p_peak = settings.peep_cmh2o

        for step in range(num_steps):
            t = step * dt
            c_eff_ml_cmh2o = self.compute_effective_compliance()
            c_eff_l_cmh2o = c_eff_ml_cmh2o / 1000.0

            # Split compliance across compartments
            # Comp 1 has steady compliance; Comp 2 scales with recruitment
            c1_l = c_eff_l_cmh2o * 0.45
            c2_l = c_eff_l_cmh2o * 0.55 * max(0.2, self.recruited_fraction)

            p_alv1 = v1_l / max(0.001, c1_l) + settings.peep_cmh2o
            p_alv2 = v2_l / max(0.001, c2_l) + settings.peep_cmh2o
            p_alv_mean = 0.5 * (p_alv1 + p_alv2)

            # Alveolar recruitment update at alveolar pressure
            self.update_recruitment(p_alv_mean, dt)

            # Pendelluft flow between compartments
            q_pend = (p_alv1 - p_alv2) / self.r_pendelluft

            if t < t_active_insp:
                # Active inspiratory flow
                q_total = q_insp
                # Flow distribution into compartments
                q1 = 0.5 * q_total - q_pend
                q2 = 0.5 * q_total + q_pend
                p_resistive = q_total * r_aw
                p_aw = p_alv_mean + p_resistive
            elif t < t_insp:
                # Inspiratory pause (zero flow, stress relaxation)
                q_total = 0.0
                q1 = -q_pend
                q2 = q_pend
                p_aw = p_alv_mean  # Plateau pressure observed
                p_plat = p_aw
            else:
                # Passive expiration
                r_exp = r_aw * 1.25
                p_driving_exp = max(0.0, p_alv_mean - settings.peep_cmh2o)
                q_exp = -p_driving_exp / max(1.0, r_exp)
                q_total = q_exp
                q1 = 0.5 * q_total - q_pend
                q2 = 0.5 * q_total + q_pend
                p_aw = max(settings.peep_cmh2o, settings.peep_cmh2o + 0.15 * p_driving_exp)

            # Numerical volume integration
            v1_l = max(0.0, v1_l + q1 * dt)
            v2_l = max(0.0, v2_l + q2 * dt)
            v_total_l = v1_l + v2_l
            v_total_ml = v_total_l * 1000.0

            p_peak = max(p_peak, p_aw)

            time_trace.append(round(t, 4))
            paw_trace.append(round(p_aw, 2))
            flow_trace.append(round(q_total, 3))
            vol_trace.append(round(v_total_ml, 2))
            rec_trace.append(round(self.recruited_fraction, 4))

        self.v_comp1_ml = v1_l * 1000.0
        self.v_comp2_ml = v2_l * 1000.0
        self.total_volume_ml = (v1_l + v2_l) * 1000.0

        # Breath mechanics calculations
        v_t_delivered = max(vol_trace) - min(vol_trace)
        peep_measured = paw_trace[-1]
        auto_peep = max(0.0, peep_measured - settings.peep_cmh2o)
        driving_pressure = max(0.1, p_plat - settings.peep_cmh2o)

        static_compliance = v_t_delivered / max(0.1, driving_pressure)
        dynamic_compliance = v_t_delivered / max(0.1, p_peak - settings.peep_cmh2o)

        # Gattinoni equation for Mechanical Power (J/min):
        # MP = 0.098 * RR * [ Vt^2 * (1/(2*Cstat) + (RR*(1+I:E)/(60*I:E))*Raw) + Vt*PEEP ]
        # Vt in Liters, Cstat in L/cmH2O, Raw in cmH2O/(L/s), PEEP in cmH2O
        vt_liters = v_t_delivered / 1000.0
        c_stat_liters = static_compliance / 1000.0
        ie = settings.i_e_ratio
        rr = settings.respiratory_rate_bpm
        flow_factor = (rr * (1.0 + ie)) / (60.0 * max(0.1, ie))
        inner_bracket = (
            (vt_liters ** 2) * (1.0 / (2.0 * max(0.005, c_stat_liters)) + flow_factor * r_aw)
            + vt_liters * settings.peep_cmh2o
        )
        mechanical_power = 0.098 * rr * inner_bracket

        if mechanical_power < 12.0 and driving_pressure <= 14.0:
            vili_category = "LOW"
        elif mechanical_power <= 17.0 and driving_pressure <= 15.0:
            vili_category = "MODERATE"
        else:
            vili_category = "CRITICAL"

        metrics = BreathMetrics(
            breath_id=breath_id,
            timestamp_s=timestamp_s,
            v_t_delivered_ml=round(v_t_delivered, 1),
            p_peak_cmh2o=round(p_peak, 2),
            p_plat_cmh2o=round(p_plat, 2),
            peep_measured_cmh2o=round(peep_measured, 2),
            driving_pressure_cmh2o=round(driving_pressure, 2),
            dynamic_compliance_ml_cmh2o=round(dynamic_compliance, 2),
            static_compliance_ml_cmh2o=round(static_compliance, 2),
            airway_resistance_cmh2o_s_l=round(r_aw, 2),
            mechanical_power_j_min=round(mechanical_power, 2),
            vili_risk_category=vili_category,
            auto_peep_cmh2o=round(auto_peep, 2),
            recruited_fraction=round(self.recruited_fraction, 3),
        )

        traces = {
            "time_s": time_trace,
            "pressure_cmh2o": paw_trace,
            "flow_l_s": flow_trace,
            "volume_ml": vol_trace,
            "recruitment": rec_trace,
        }

        return metrics, traces
