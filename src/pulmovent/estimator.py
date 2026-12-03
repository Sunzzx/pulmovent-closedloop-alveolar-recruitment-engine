"""
Recursive Least Squares (RLS) Online Parameter Estimator for Respiratory Mechanics.
"""

from typing import Dict, List, Optional, Tuple


class RecursiveLeastSquaresEstimator:
    """
    Online breath-by-breath and continuous sample-level parameter estimation
    of respiratory elastance (E = 1/C), resistance (Raw), and intrinsic PEEP (P0)
    using an adaptive Recursive Least Squares formulation with exponential forgetting.
    
    Equation of Motion:
        P_aw(t) = E_rs * V(t) + R_aw * Flow(t) + P0
    """

    def __init__(self, forgetting_factor: float = 0.985, initial_covariance: float = 1000.0):
        self.lam = forgetting_factor  # lambda in (0.95, 1.0]
        # theta = [E_rs (cmH2O/L), R_aw (cmH2O/(L/s)), P0 (cmH2O)]
        self.theta = [35.0, 10.0, 8.0]
        # P covariance matrix (3x3)
        self.p_matrix = [
            [initial_covariance, 0.0, 0.0],
            [0.0, initial_covariance, 0.0],
            [0.0, 0.0, initial_covariance],
        ]
        self.sample_count = 0
        self.history_compliance: List[float] = []
        self.history_resistance: List[float] = []

    @property
    def elastance(self) -> float:
        return max(5.0, self.theta[0])

    @property
    def compliance_ml_cmh2o(self) -> float:
        # C = 1 / E. Since E is in cmH2O/L, C_L = 1/E, C_ml = 1000 / E
        return round(1000.0 / self.elastance, 2)

    @property
    def resistance(self) -> float:
        return max(1.0, round(self.theta[1], 2))

    @property
    def peep_intrinsic(self) -> float:
        return max(0.0, round(self.theta[2], 2))

    def update(self, volume_ml: float, flow_l_s: float, paw_cmh2o: float) -> Tuple[float, float, float]:
        """
        Perform single sample RLS update step.
        Returns updated (compliance_ml_cmh2o, resistance, p0).
        """
        # Regressor vector phi = [V_L, Flow_L_s, 1.0]
        v_l = volume_ml / 1000.0
        phi = [v_l, flow_l_s, 1.0]

        # Matrix-vector product P * phi
        p_phi = [
            sum(self.p_matrix[i][j] * phi[j] for j in range(3))
            for i in range(3)
        ]

        # Denominator: lambda + phi^T * P * phi
        phi_p_phi = sum(phi[i] * p_phi[i] for i in range(3))
        denom = self.lam + phi_p_phi

        if denom < 1e-6:
            return self.compliance_ml_cmh2o, self.resistance, self.peep_intrinsic

        # Kalman gain vector k = (P * phi) / denom
        k = [p_phi[i] / denom for i in range(3)]

        # Output prediction error e = y - phi^T * theta
        y_pred = sum(phi[i] * self.theta[i] for i in range(3))
        err = paw_cmh2o - y_pred

        # Avoid windup during static or low flow/volume perturbations
        deadzone = 0.05
        if abs(err) > deadzone:
            for i in range(3):
                self.theta[i] += k[i] * err

        # Covariance update: P = (P - k * phi^T * P) / lambda
        new_p = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                val = (self.p_matrix[i][j] - k[i] * p_phi[j]) / self.lam
                # Numerical clamping to prevent divergence
                new_p[i][j] = max(-1e5, min(1e5, val))

        # Trace bounding / regularization
        trace = new_p[0][0] + new_p[1][1] + new_p[2][2]
        if trace > 50000.0:
            scale = 50000.0 / trace
            for i in range(3):
                for j in range(3):
                    new_p[i][j] *= scale

        self.p_matrix = new_p
        self.sample_count += 1

        # Physiological parameter guards
        self.theta[0] = max(8.0, min(120.0, self.theta[0]))  # Elastance 8 to 120 cmH2O/L
        self.theta[1] = max(2.0, min(60.0, self.theta[1]))   # Resistance 2 to 60 cmH2O/(L/s)
        self.theta[2] = max(0.0, min(40.0, self.theta[2]))   # P0 0 to 40 cmH2O

        return self.compliance_ml_cmh2o, self.resistance, self.peep_intrinsic

    def fit_breath(
        self,
        vol_trace: List[float],
        flow_trace: List[float],
        paw_trace: List[float],
    ) -> Dict[str, float]:
        """
        Fit an entire breath cycle waveform and return aggregated mechanics metrics.
        """
        n = min(len(vol_trace), len(flow_trace), len(paw_trace))
        if n < 5:
            return {
                "compliance_ml_cmh2o": self.compliance_ml_cmh2o,
                "resistance_cmh2o_s_l": self.resistance,
                "intrinsic_peep_cmh2o": self.peep_intrinsic,
                "r_squared": 0.0,
            }

        for i in range(n):
            self.update(vol_trace[i], flow_trace[i], paw_trace[i])

        # Calculate coefficient of determination R^2
        y_true = paw_trace[:n]
        y_pred = [
            (vol_trace[i] / 1000.0) * self.theta[0]
            + flow_trace[i] * self.theta[1]
            + self.theta[2]
            for i in range(n)
        ]

        mean_y = sum(y_true) / n
        ss_tot = sum((y - mean_y) ** 2 for y in y_true)
        ss_res = sum((y_true[i] - y_pred[i]) ** 2 for i in range(n))

        r_squared = 1.0 - (ss_res / max(1e-4, ss_tot)) if ss_tot > 1e-4 else 0.9
        r_squared = max(0.0, min(1.0, r_squared))

        c_est = self.compliance_ml_cmh2o
        r_est = self.resistance
        self.history_compliance.append(c_est)
        self.history_resistance.append(r_est)

        return {
            "compliance_ml_cmh2o": c_est,
            "resistance_cmh2o_s_l": r_est,
            "intrinsic_peep_cmh2o": self.peep_intrinsic,
            "r_squared": round(r_squared, 3),
        }
