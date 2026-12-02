"""Reproducible spectral-frequency baseline for CUMCM 2025 Problem B.

The script estimates epitaxial-layer thickness from the dominant fringe
frequency in wavenumber space. It is intentionally compact and portable; the
original competition scripts are preserved separately in ``legacy/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class SampleConfig:
    sample: str
    filename: str
    material: str
    incident_angle_deg: float
    refractive_index: float
    fit_min_cm1: float
    fit_max_cm1: float


@dataclass(frozen=True)
class Estimate:
    sample: str
    material: str
    incident_angle_deg: float
    refractive_index: float
    fit_range_cm1: str
    dominant_frequency_cm: float
    fringe_period_cm1: float
    thickness_um: float


SAMPLES = (
    SampleConfig("attachment_1", "attachment_1.xlsx", "SiC", 10.0, 2.65, 1200.0, 4000.0),
    SampleConfig("attachment_2", "attachment_2.xlsx", "SiC", 15.0, 2.65, 1200.0, 4000.0),
    SampleConfig("attachment_3", "attachment_3.xlsx", "Si", 10.0, 3.42, 400.0, 3000.0),
    SampleConfig("attachment_4", "attachment_4.xlsx", "Si", 15.0, 3.42, 400.0, 3000.0),
)


def load_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_excel(path)
    wavenumber = pd.to_numeric(frame.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    reflectance = pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(wavenumber) & np.isfinite(reflectance)
    wavenumber, reflectance = wavenumber[valid], reflectance[valid]
    order = np.argsort(wavenumber)
    wavenumber, reflectance = wavenumber[order], reflectance[order]
    if np.nanmax(reflectance) > 2.0:
        reflectance = reflectance / 100.0
    return wavenumber, reflectance


def odd_window(length: int, preferred: int = 1001) -> int:
    window = min(preferred, length - 1 if length % 2 == 0 else length)
    if window % 2 == 0:
        window -= 1
    if window < 5:
        raise ValueError("Not enough samples for Savitzky-Golay detrending")
    return window


def estimate_sample(path: Path, config: SampleConfig) -> tuple[Estimate, dict[str, np.ndarray]]:
    wavenumber, reflectance = load_spectrum(path)
    selected = (wavenumber >= config.fit_min_cm1) & (wavenumber <= config.fit_max_cm1)
    x, y = wavenumber[selected], reflectance[selected]
    if len(x) < 100:
        raise ValueError(f"{config.sample}: fewer than 100 samples in the fitting range")

    baseline = savgol_filter(y, odd_window(len(y)), polyorder=3)
    residual = y - baseline
    windowed = (residual - residual.mean()) * np.hanning(len(residual))
    step = float(np.mean(np.diff(x)))
    nfft = 1 << int(np.ceil(np.log2(len(windowed) * 16)))
    frequencies = np.fft.rfftfreq(nfft, d=step)
    amplitudes = np.abs(np.fft.rfft(windowed, n=nfft))
    search = (frequencies >= 0.001) & (frequencies <= 0.008)
    dominant_index = np.flatnonzero(search)[np.argmax(amplitudes[search])]
    frequency = float(frequencies[dominant_index])

    theta_0 = np.deg2rad(config.incident_angle_deg)
    cos_theta_layer = float(np.sqrt(1.0 - (np.sin(theta_0) / config.refractive_index) ** 2))
    thickness_um = frequency * 1.0e4 / (2.0 * config.refractive_index * cos_theta_layer)

    estimate = Estimate(
        sample=config.sample,
        material=config.material,
        incident_angle_deg=config.incident_angle_deg,
        refractive_index=config.refractive_index,
        fit_range_cm1=f"{config.fit_min_cm1:.0f}-{config.fit_max_cm1:.0f}",
        dominant_frequency_cm=frequency,
        fringe_period_cm1=1.0 / frequency,
        thickness_um=thickness_um,
    )
    diagnostics = {
        "wavenumber": x,
        "reflectance": y,
        "baseline": baseline,
        "residual": residual,
        "frequency": frequencies,
        "amplitude": amplitudes,
    }
    return estimate, diagnostics


def save_diagnostics(output_path: Path, estimates: list[Estimate], diagnostics: list[dict[str, np.ndarray]]) -> None:
    fig, axes = plt.subplots(len(estimates), 2, figsize=(12, 10), constrained_layout=True)
    for row, (estimate, diagnostic) in enumerate(zip(estimates, diagnostics, strict=True)):
        ax_signal, ax_fft = axes[row]
        ax_signal.plot(diagnostic["wavenumber"], diagnostic["reflectance"], lw=0.8, label="Measured")
        ax_signal.plot(diagnostic["wavenumber"], diagnostic["baseline"], lw=1.2, label="Baseline")
        ax_signal.set_title(f"{estimate.sample}: selected spectrum")
        ax_signal.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax_signal.set_ylabel("Reflectance")
        ax_signal.legend(fontsize=8)

        frequency = diagnostic["frequency"]
        amplitude = diagnostic["amplitude"]
        shown = (frequency >= 0.001) & (frequency <= 0.008)
        ax_fft.plot(frequency[shown], amplitude[shown], lw=1.0)
        ax_fft.axvline(estimate.dominant_frequency_cm, color="tab:red", ls="--", lw=1.0)
        ax_fft.set_title(f"Dominant frequency; d = {estimate.thickness_um:.3f} um")
        ax_fft.set_xlabel("Frequency (cm)")
        ax_fft.set_ylabel("FFT amplitude")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def material_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for material, group in frame.groupby("material", sort=False):
        values = group["thickness_um"].to_numpy(dtype=float)
        mean = float(values.mean())
        rows.append(
            {
                "material": material,
                "mean_thickness_um": mean,
                "angle_difference_um": float(np.ptp(values)),
                "relative_angle_difference_pct": float(np.ptp(values) / mean * 100.0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    estimates: list[Estimate] = []
    diagnostics: list[dict[str, np.ndarray]] = []
    for config in SAMPLES:
        estimate, diagnostic = estimate_sample(args.data_dir / config.filename, config)
        estimates.append(estimate)
        diagnostics.append(diagnostic)

    detail = pd.DataFrame(asdict(estimate) for estimate in estimates)
    summary = material_summary(detail)
    detail.to_csv(args.output_dir / "baseline_estimates.csv", index=False, float_format="%.8f")
    summary.to_csv(args.output_dir / "material_summary.csv", index=False, float_format="%.8f")
    save_diagnostics(args.output_dir / "baseline_diagnostics.png", estimates, diagnostics)
    payload = {"estimates": detail.to_dict(orient="records"), "summary": summary.to_dict(orient="records")}
    (args.output_dir / "baseline_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

