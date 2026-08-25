"""Generate reproducible synthetic agricultural machinery telemetry."""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "agricultural_machine_telemetry.csv"


def generate_dataset(n_samples: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """Return a synthetic dataset with realistic nonlinear risk relationships."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")

    rng = np.random.default_rng(seed)
    machine_type = rng.choice(
        ["tractor", "combine_harvester", "sprayer"],
        size=n_samples,
        p=[0.48, 0.27, 0.25],
    )
    age_years = np.clip(rng.gamma(2.3, 2.2, n_samples), 0.2, 18.0)
    operating_hours = np.clip(age_years * rng.normal(720, 130, n_samples), 120, 15000)
    workload_pct = np.clip(rng.normal(69, 17, n_samples), 20, 100)
    ambient_temperature_c = np.clip(rng.normal(29, 7, n_samples), 8, 46)
    days_since_maintenance = np.clip(rng.gamma(2.1, 32, n_samples), 1, 240)
    prior_failures = np.clip(rng.poisson(0.25 + age_years / 12), 0, 6)

    engine_temperature_c = np.clip(
        68 + 0.22 * workload_pct + 0.13 * ambient_temperature_c
        + 0.65 * age_years + rng.normal(0, 5, n_samples),
        65,
        120,
    )
    vibration_mm_s = np.clip(
        1.4 + 0.17 * age_years + 0.018 * workload_pct
        + 0.28 * prior_failures + rng.normal(0, 0.65, n_samples),
        0.4,
        10,
    )
    oil_pressure_bar = np.clip(
        5.1 - 0.08 * age_years - 0.006 * days_since_maintenance
        + rng.normal(0, 0.35, n_samples),
        1.2,
        6.2,
    )
    fuel_consumption_l_h = np.clip(
        6 + 0.22 * workload_pct + 0.17 * age_years
        + (machine_type == "combine_harvester") * 7 + rng.normal(0, 2.2, n_samples),
        5,
        42,
    )
    dust_level = rng.choice(["low", "medium", "high"], n_samples, p=[0.25, 0.48, 0.27])

    risk_score = (
        -4.2
        + 0.035 * (engine_temperature_c - 85)
        + 0.42 * (vibration_mm_s - 3)
        - 0.55 * (oil_pressure_bar - 3.8)
        + 0.010 * (days_since_maintenance - 60)
        + 0.36 * prior_failures
        + 0.018 * (workload_pct - 65)
        + 0.50 * (dust_level == "high")
        + 0.22 * (machine_type == "combine_harvester")
        + 0.00006 * operating_hours
        + 0.75 * ((engine_temperature_c > 100) & (vibration_mm_s > 4.5))
    )
    probability = 1 / (1 + np.exp(-risk_score))
    failure = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "machine_id": [f"M-{i:05d}" for i in range(1, n_samples + 1)],
            "machine_type": machine_type,
            "age_years": age_years.round(2),
            "operating_hours": operating_hours.round(0).astype(int),
            "workload_pct": workload_pct.round(2),
            "ambient_temperature_c": ambient_temperature_c.round(2),
            "engine_temperature_c": engine_temperature_c.round(2),
            "vibration_mm_s": vibration_mm_s.round(3),
            "oil_pressure_bar": oil_pressure_bar.round(3),
            "fuel_consumption_l_h": fuel_consumption_l_h.round(2),
            "days_since_maintenance": days_since_maintenance.round(0).astype(int),
            "prior_failures": prior_failures,
            "dust_level": dust_level,
            "failure_next_30_days": failure,
        }
    )


def main(output_path: Path = DEFAULT_OUTPUT) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv(output_path, index=False)
    rate = dataset["failure_next_30_days"].mean()
    print(f"Saved {len(dataset):,} records to {output_path}")
    print(f"Positive class rate: {rate:.2%}")


if __name__ == "__main__":
    main()
