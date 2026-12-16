"""Hardware energy measurement (Intel RAPL / battery / TDP estimate) and cost calculation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

RAPL_ENERGY_PATHS = (
    Path("/sys/class/powercap/intel-rapl:0/energy_uj"),
    Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"),
)


@dataclass(slots=True)
class EnergyReading:
    duration_seconds: float
    energy_joules: float
    avg_watts: float
    source: str  # "rapl" | "battery" | "estimated"


def _read_rapl_uj() -> int | None:
    for path in RAPL_ENERGY_PATHS:
        try:
            if path.is_file():
                return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return None


def _read_battery_watts() -> float | None:
    supply_root = Path("/sys/class/power_supply")
    if not supply_root.is_dir():
        return None
    for bat in sorted(supply_root.glob("BAT*")):
        power_file = bat / "power_now"
        status_file = bat / "status"
        try:
            if status_file.is_file() and status_file.read_text(encoding="utf-8").strip().lower() != "discharging":
                continue
            if power_file.is_file():
                uw = int(power_file.read_text(encoding="utf-8").strip())
                if uw > 0:
                    return uw / 1_000_000.0
        except (OSError, ValueError):
            continue
    return None


class EnergyMeter:
    """Measures energy over an inference span, falling back cleanly when RAPL isn't readable."""

    def __init__(self, fallback_watts: float = 15.0) -> None:
        self.fallback_watts = fallback_watts
        self._t0: float = 0.0
        self._rapl0: int | None = None
        self._bat_w0: float | None = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._rapl0 = _read_rapl_uj()
        self._bat_w0 = _read_battery_watts() if self._rapl0 is None else None

    def stop(self) -> EnergyReading:
        dt = max(time.perf_counter() - self._t0, 1e-6)

        if self._rapl0 is not None:
            rapl1 = _read_rapl_uj()
            if rapl1 is not None and rapl1 >= self._rapl0:
                joules = (rapl1 - self._rapl0) / 1_000_000.0
                return EnergyReading(
                    duration_seconds=dt,
                    energy_joules=joules,
                    avg_watts=joules / dt,
                    source="rapl",
                )

        if self._bat_w0 is not None:
            bat_w1 = _read_battery_watts() or self._bat_w0
            avg_w = (self._bat_w0 + bat_w1) / 2.0
            return EnergyReading(
                duration_seconds=dt,
                energy_joules=avg_w * dt,
                avg_watts=avg_w,
                source="battery",
            )

        joules = self.fallback_watts * dt
        return EnergyReading(
            duration_seconds=dt,
            energy_joules=joules,
            avg_watts=self.fallback_watts,
            source="estimated",
        )


def estimate_cost_usd(
    *,
    route_target: str,
    input_tokens: int,
    output_tokens: int,
    cloud_input_cost_per_1m: float = 0.15,
    cloud_output_cost_per_1m: float = 0.60,
) -> float:
    """Estimate API dollar cost ($0 for local runs, token-priced for cloud runs)."""
    if route_target == "local":
        return 0.0
    in_cost = (max(input_tokens, 0) / 1_000_000.0) * cloud_input_cost_per_1m
    out_cost = (max(output_tokens, 0) / 1_000_000.0) * cloud_output_cost_per_1m
    return round(in_cost + out_cost, 6)
