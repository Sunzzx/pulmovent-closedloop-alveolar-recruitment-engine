"""
PulmoVent Command Line Interface.
"""

import argparse
import sys
from .types import PatientState, VentilatorSettings
from .mechanics import TwoCompartmentLungModel
from .recruitment import AlveolarRecruitmentController, RecruitmentPhase
from .controller import ClosedLoopVentilationController
from .estimator import RecursiveLeastSquaresEstimator


def run_simulation(breaths: int = 20, ards_severity: str = "severe"):
    print(f"\n=== PulmoVent ARDS Closed-Loop Simulation ({ards_severity.upper()} ARDS) ===")
    base_comp = 22.0 if ards_severity == "severe" else 32.0
    patient = PatientState(
        predicted_body_weight_kg=70.0,
        baseline_compliance=base_comp,
        static_compliance_max=65.0,
        recruited_fraction=0.30,
    )

    model = TwoCompartmentLungModel(patient)
    settings = VentilatorSettings(
        tidal_volume_target_ml=420.0,
        respiratory_rate_bpm=18.0,
        peep_cmh2o=10.0,
    )
    controller = ClosedLoopVentilationController(patient, settings)
    estimator = RecursiveLeastSquaresEstimator()

    print(f"Initial Patient: PBW={patient.predicted_body_weight_kg}kg | C_base={patient.baseline_compliance} ml/cmH2O")
    print(f"Target Vt: {settings.tidal_volume_target_ml} ml (6 ml/kg) | Initial PEEP: {settings.peep_cmh2o} cmH2O\n")
    print(f"{'Breath':<7}{'PEEP':<8}{'P_peak':<9}{'P_plat':<9}{'DeltaP':<9}{'C_stat':<9}{'MechPow':<10}{'VILI':<10}{'PaO2/FiO2':<10}")
    print("-" * 80)

    for b in range(1, breaths + 1):
        metrics, traces = model.simulate_breath(b, settings, timestamp_s=b * 3.33)
        estimator.fit_breath(traces["volume_ml"], traces["flow_l_s"], traces["pressure_cmh2o"])
        settings, alarms = controller.step(metrics)

        print(
            f"{b:<7}{metrics.peep_measured_cmh2o:<8.1f}{metrics.p_peak_cmh2o:<9.1f}"
            f"{metrics.p_plat_cmh2o:<9.1f}{metrics.driving_pressure_cmh2o:<9.1f}"
            f"{metrics.static_compliance_ml_cmh2o:<9.1f}{metrics.mechanical_power_j_min:<10.2f}"
            f"{metrics.vili_risk_category:<10}{patient.pao2_fio2_ratio:<10.1f}"
        )
        for a in alarms:
            print(f"  [ALARM {a.severity.value}] {a.message}")

    print("-" * 80)
    print(f"Simulation Complete. Final Est C_rs: {estimator.compliance_ml_cmh2o} ml/cmH2O | Raw: {estimator.resistance} cmH2O/(L/s)\n")


def main():
    parser = argparse.ArgumentParser(description="PulmoVent Autonomous Closed-Loop ARDS Ventilation Engine")
    subparsers = parser.add_subparsers(dest="command")

    sim_parser = subparsers.add_parser("simulate", help="Simulate closed-loop mechanical ventilation")
    sim_parser.add_argument("--breaths", type=int, default=15, help="Number of breaths")
    sim_parser.add_argument("--ards", type=str, default="severe", choices=["mild", "moderate", "severe"])

    demo_parser = subparsers.add_parser("demo", help="Run full interactive visual recruitment demo")

    args = parser.parse_args()

    if args.command == "simulate":
        run_simulation(args.breaths, args.ards)
    elif args.command == "demo" or len(sys.argv) == 1:
        from .demo import run_full_demo
        run_full_demo()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
