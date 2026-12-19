"""Real-time acoustic array drone detection primitives.

The engine accepts the installed array's measured microphone coordinates.
Distance is reported only for pressure-calibrated samples and a matching
one-metre source level; received level alone cannot distinguish source power
from source distance. Atmospheric absorption is a configurable power-law
approximation, so range accuracy depends on the supplied environmental model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import median_filter
from scipy.special import expit

__all__ = ["EngineConfig", "DetectionResult", "MathematicalDroneEngine"]


@dataclass(frozen=True)
class EngineConfig:
    """All tunable acquisition, DSP, scoring, and spatial parameters.

    ``mic_positions`` uses XYZ coordinates in metres. The default 10-degree
    full-sphere steering table occupies about 396 MiB; increase the angular
    steps or narrow the beamforming band when the Jetson memory budget is lower.
    """

    mic_positions: np.ndarray
    sample_rate: int = 48_000
    frame_samples: int = 4_800
    array_channels: int = 128
    active_band_hz: tuple[float, float] = (20.0, 20_000.0)
    bpf_range_hz: tuple[float, float] = (80.0, 600.0)
    beamform_band_hz: tuple[float, float] = (80.0, 6_000.0)
    max_harmonics: int = 8
    whitening_window_hz: float = 75.0
    whitening_reference_ratio: float = 1.0
    numerical_epsilon: float = 1e-12
    harmonic_score_scale: float = 4.0
    no_fundamental_score: float = 0.0
    coherence_threshold: float = 4.5
    jitter_bounds_pct: tuple[float, float] = (0.3, 6.0)
    jitter_reject_pct: float = 15.0
    jitter_transition_pct: float = 0.15
    rpm_cold_start_score: float = 0.5
    rpm_history_frames: int = 12
    percent_scale: float = 100.0
    frequency_bin_fraction_limit: float = 0.5
    one_sided_energy_factor: float = 2.0
    pressure_db_factor: float = 20.0
    normalized_score_bounds: tuple[float, float] = (0.0, 1.0)
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20)
    distance_bounds_m: tuple[float, float] = (10.0, 1_000.0)
    azimuth_bounds_deg: tuple[float, float] = (0.0, 360.0)
    azimuth_step_deg: float = 10.0
    elevation_bounds_deg: tuple[float, float] = (-90.0, 90.0)
    elevation_step_deg: float = 10.0
    speed_of_sound_m_s: float = 343.0
    steering_frequency_chunk_bins: int = 32
    source_level_db_spl_at_1m: float | None = None
    pressure_reference_pa: float = 20e-6
    range_lut_points: int = 512
    atmospheric_absorption_db_per_m_at_1khz: float = 0.0
    atmospheric_absorption_reference_hz: float = 1_000.0
    atmospheric_absorption_frequency_exponent: float = 2.0
    hann_periodic: bool = False
    # A plate has a shared sample clock. Different plates need not share one.
    plate_channels: int | None = None

    def __post_init__(self) -> None:
        if self.plate_channels is not None and (
            self.plate_channels < 1 or self.array_channels % self.plate_channels
        ):
            raise ValueError("plate_channels must divide array_channels")
        positions = np.asarray(self.mic_positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("mic_positions must have shape (M, 3)")
        if positions.shape[0] != self.array_channels:
            raise ValueError(
                f"mic_positions has {positions.shape[0]} rows; "
                f"array_channels is {self.array_channels}"
            )
        if not np.isfinite(positions).all():
            raise ValueError("mic_positions must contain only finite coordinates")
        positions = positions.copy()
        positions.setflags(write=False)
        object.__setattr__(self, "mic_positions", positions)

        if self.array_channels <= 0 or self.sample_rate <= 0 or self.frame_samples < 2:
            raise ValueError("channels and sample rate must be positive; frame must have bins")
        if self.max_harmonics <= 0 or self.steering_frequency_chunk_bins <= 0:
            raise ValueError("harmonic count and steering chunk size must be positive")
        if self.rpm_history_frames < 2 or self.range_lut_points < 2:
            raise ValueError("history and range lookup sizes must be at least two")
        nyquist_hz = self.sample_rate / 2
        for name in ("active_band_hz", "bpf_range_hz", "beamform_band_hz"):
            band = getattr(self, name)
            if len(band) != 2 or band[0] < 0 or band[1] <= band[0] or band[1] > nyquist_hz:
                raise ValueError(f"{name} must be an increasing band within Nyquist")
        if self.bpf_range_hz[0] < self.active_band_hz[0] or self.bpf_range_hz[1] > self.active_band_hz[1]:
            raise ValueError("bpf_range_hz must lie inside active_band_hz")
        if self.beamform_band_hz[0] < self.active_band_hz[0] or self.beamform_band_hz[1] > self.active_band_hz[1]:
            raise ValueError("beamform_band_hz must lie inside active_band_hz")
        if len(self.weights) != 3 or any(weight < 0 for weight in self.weights):
            raise ValueError("weights must contain three nonnegative scores")
        if not np.isclose(sum(self.weights), 1.0):
            raise ValueError("weights must sum to one")
        if len(self.normalized_score_bounds) != 2 or not (
            0.0 <= self.normalized_score_bounds[0] < self.normalized_score_bounds[1] <= 1.0
        ):
            raise ValueError("normalized_score_bounds must lie within [0, 1]")
        if self.whitening_window_hz <= 0 or self.coherence_threshold <= 0:
            raise ValueError("whitening_window_hz and coherence_threshold must be positive")
        if self.numerical_epsilon <= 0 or self.harmonic_score_scale <= 0:
            raise ValueError("numerical_epsilon and harmonic_score_scale must be positive")
        if self.whitening_reference_ratio <= 0 or self.pressure_reference_pa <= 0:
            raise ValueError("whitening and pressure references must be positive")
        if self.jitter_transition_pct <= 0 or self.percent_scale <= 0:
            raise ValueError("jitter transition and percent scale must be positive")
        if not 0.0 <= self.no_fundamental_score <= 1.0 or not 0.0 <= self.rpm_cold_start_score <= 1.0:
            raise ValueError("cold-start and no-fundamental scores must be normalized")
        if not 0.0 <= self.frequency_bin_fraction_limit <= 0.5:
            raise ValueError("frequency-bin interpolation limit must be at most half a bin")
        if self.one_sided_energy_factor <= 0 or self.pressure_db_factor <= 0:
            raise ValueError("energy and pressure decibel factors must be positive")
        if len(self.jitter_bounds_pct) != 2 or not (
            0 <= self.jitter_bounds_pct[0] < self.jitter_bounds_pct[1] <= self.jitter_reject_pct
        ):
            raise ValueError("jitter bounds must be ordered within jitter_reject_pct")
        if len(self.distance_bounds_m) != 2 or not (
            0 < self.distance_bounds_m[0] < self.distance_bounds_m[1]
        ):
            raise ValueError("distance_bounds_m must be positive and increasing")
        if len(self.azimuth_bounds_deg) != 2 or not (
            self.azimuth_bounds_deg[0] < self.azimuth_bounds_deg[1]
        ):
            raise ValueError("azimuth_bounds_deg must be increasing")
        if self.azimuth_step_deg <= 0 or self.elevation_step_deg <= 0:
            raise ValueError("angular grid steps must be positive")
        if len(self.elevation_bounds_deg) != 2 or not (
            -90 <= self.elevation_bounds_deg[0] < self.elevation_bounds_deg[1] <= 90
        ):
            raise ValueError("elevation bounds must lie within [-90, 90]")
        if (
            self.speed_of_sound_m_s <= 0
            or self.atmospheric_absorption_reference_hz <= 0
            or self.atmospheric_absorption_frequency_exponent <= 0
        ):
            raise ValueError("sound speed and atmospheric absorption parameters must be positive")
        if self.atmospheric_absorption_db_per_m_at_1khz < 0:
            raise ValueError("atmospheric absorption cannot be negative")
        if self.source_level_db_spl_at_1m is not None and not np.isfinite(
            self.source_level_db_spl_at_1m
        ):
            raise ValueError("source_level_db_spl_at_1m must be finite")


@dataclass
class DetectionResult:
    math_prob: float
    spatial_valid: bool
    azimuth_deg: float
    elevation_deg: float
    distance_m: float | None
    fundamental_bpf_hz: float
    diagnostics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping, converting NumPy scalar values."""
        result = asdict(self)
        return {
            key: ({name: float(value) for name, value in item.items()} if isinstance(item, dict)
                  else bool(item) if isinstance(item, (bool, np.bool_))
                  else float(item) if isinstance(item, (int, float, np.number))
                  else item)
            for key, item in result.items()
        }


class MathematicalDroneEngine:
    """Precomputed frame-level DSP state shared by detector stages."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.frequency_bins_hz = np.fft.rfftfreq(
            config.frame_samples, d=1.0 / config.sample_rate
        ).astype(np.float32)
        self.frequency_resolution_hz = float(self.frequency_bins_hz[1] - self.frequency_bins_hz[0])
        self.active_bin_indices = np.flatnonzero(
            (self.frequency_bins_hz >= config.active_band_hz[0])
            & (self.frequency_bins_hz <= config.active_band_hz[1])
        )
        self.bpf_bin_indices = np.flatnonzero(
            (self.frequency_bins_hz >= config.bpf_range_hz[0])
            & (self.frequency_bins_hz <= config.bpf_range_hz[1])
        )
        self.beamform_bin_indices = np.flatnonzero(
            (self.frequency_bins_hz >= config.beamform_band_hz[0])
            & (self.frequency_bins_hz <= config.beamform_band_hz[1])
        )
        if not (
            self.active_bin_indices.size
            and self.bpf_bin_indices.size
            and self.beamform_bin_indices.size
        ):
            raise ValueError("configured frequency bands must contain at least one FFT bin")
        self.active_bin_slice = slice(self.active_bin_indices[0], self.active_bin_indices[-1] + 1)
        self.bpf_bin_slice = slice(self.bpf_bin_indices[0], self.bpf_bin_indices[-1] + 1)
        self.beamform_bin_slice = slice(
            self.beamform_bin_indices[0], self.beamform_bin_indices[-1] + 1
        )
        self.active_mask = np.zeros(self.frequency_bins_hz.shape, dtype=bool)
        self.bpf_mask = np.zeros(self.frequency_bins_hz.shape, dtype=bool)
        self.beamform_mask = np.zeros(self.frequency_bins_hz.shape, dtype=bool)
        self.active_mask[self.active_bin_indices] = True
        self.bpf_mask[self.bpf_bin_indices] = True
        self.beamform_mask[self.beamform_bin_indices] = True
        self.hann_window = np.hanning(config.frame_samples).astype(np.float32)
        if config.hann_periodic:
            self.hann_window = np.hanning(config.frame_samples + 1)[:-1].astype(np.float32)
        self.hann_window_sum = float(self.hann_window.sum())
        whitening_bins = max(
            1, int(np.rint(config.whitening_window_hz / self.frequency_resolution_hz))
        )
        self.whitening_window_bins = whitening_bins + (whitening_bins + 1) % 2

        self.range_distance_grid_m = np.geomspace(
            config.distance_bounds_m[0],
            config.distance_bounds_m[1],
            config.range_lut_points,
        ).astype(np.float32)
        absorption_db_per_m = (
            config.atmospheric_absorption_db_per_m_at_1khz
            * np.power(
                self.frequency_bins_hz / config.atmospheric_absorption_reference_hz,
                config.atmospheric_absorption_frequency_exponent,
            ).astype(np.float32, copy=False)
        )
        self.range_loss_lut_db = (
            config.pressure_db_factor * np.log10(self.range_distance_grid_m[:, None])
            + self.range_distance_grid_m[:, None] * absorption_db_per_m[None, :]
        ).astype(np.float32, copy=False)
        self._init_spectral_state()

        self.azimuths_deg = np.arange(
            config.azimuth_bounds_deg[0],
            config.azimuth_bounds_deg[1],
            config.azimuth_step_deg,
            dtype=np.float32,
        )
        self.elevations_deg = np.arange(
            config.elevation_bounds_deg[0],
            config.elevation_bounds_deg[1] + config.numerical_epsilon,
            config.elevation_step_deg,
            dtype=np.float32,
        )
        azimuth_rad, elevation_rad = np.meshgrid(
            np.deg2rad(self.azimuths_deg), np.deg2rad(self.elevations_deg), indexing="ij"
        )
        direction = np.stack(
            (
                np.cos(elevation_rad) * np.cos(azimuth_rad),
                np.cos(elevation_rad) * np.sin(azimuth_rad),
                np.sin(elevation_rad),
            ),
            axis=-1,
        ).astype(np.float32)
        self.steering_delays_s = np.einsum(
            "aed,md->aem", direction, config.mic_positions, optimize=True
        ) / np.float32(config.speed_of_sound_m_s)
        self.beamform_frequencies_hz = self.frequency_bins_hz[self.beamform_bin_indices]
        # Store delays only. Allocate steering weights just for supported frequencies.
        self._spatial_diagnostics = {}
        self._maps = None
        self._pitch = None

    def reset(self):
        self._f0_history.clear()
        self._maps = None
        self._pitch = None

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        """Process one channel-major frame through the shared frame pipeline.

        ``frame`` must contain calibrated floating-point pressure samples when
        range is expected to be meaningful. The transform and phase matrix are
        produced once by ``_compute_whitened_spectrum`` and reused downstream.
        """
        complex_fft, whitened_psd = self._compute_whitened_spectrum(frame)
        f0_hz, harmonic_bins, harmonic_score = self._detect_harmonic_comb(whitened_psd)
        rpm_stability = self._evaluate_rpm_stability(f0_hz)
        if not self._pitch or abs(f0_hz - self._pitch) > .12*self._pitch:
            self._maps = None
        self._pitch = f0_hz
        azimuth, elevation, distance, coherence, spatial_valid = self._localize_3d(
            complex_fft, harmonic_bins
        )

        components = np.asarray(
            (harmonic_score, rpm_stability, coherence), dtype=np.float64
        )
        result_coordinates = np.asarray((f0_hz, azimuth, elevation), dtype=np.float64)
        distance_is_finite = distance is None or np.isfinite(distance)
        if (
            not np.isfinite(components).all()
            or not np.isfinite(result_coordinates).all()
            or not distance_is_finite
        ):
            raise FloatingPointError("DSP stages returned a non-finite frame result")
        score_min, score_max = self.config.normalized_score_bounds
        components = np.clip(components, score_min, score_max)
        probability = float(
            np.clip(np.dot(self.config.weights, components), score_min, score_max)
        )
        diagnostics = {
            "harmonic_score": float(np.clip(harmonic_score, score_min, score_max)),
            "rpm_stability": float(np.clip(rpm_stability, score_min, score_max)),
            "spatial_coherence": float(np.clip(coherence, score_min, score_max)),
            "harmonic_count": float(np.asarray(harmonic_bins).size),
            "range_calibrated": float(distance is not None),
        }
        diagnostics.update(self._spatial_diagnostics)
        return DetectionResult(
            math_prob=probability,
            spatial_valid=bool(spatial_valid),
            azimuth_deg=float(azimuth),
            elevation_deg=float(elevation),
            distance_m=None if distance is None else float(distance),
            fundamental_bpf_hz=float(f0_hz),
            diagnostics=diagnostics,
        )

    def _init_spectral_state(self) -> None:
        """Prepare fixed-size per-engine buffers used by the spectral stages."""
        self._f0_history = deque(maxlen=self.config.rpm_history_frames)
        self.phase_matrix = np.zeros(
            (self.config.array_channels, self.frequency_bins_hz.size), dtype=np.float32
        )
        self._whitened_psd = np.zeros_like(self.phase_matrix)

    def _compute_whitened_spectrum(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the shared frame RFFT, phase matrix, and whitened power."""
        audio = np.asarray(frame, dtype=np.float32)
        expected_shape = (self.config.array_channels, self.config.frame_samples)
        if audio.shape != expected_shape:
            raise ValueError(f"frame must have shape {expected_shape}; got {audio.shape}")
        if not np.isfinite(audio).all():
            raise ValueError("frame must contain only finite samples")

        complex_fft = rfft(audio * self.hann_window[None, :], axis=-1)
        complex_fft[:, ~self.active_mask] = np.complex64(0.0)
        self.phase_matrix[...] = np.angle(complex_fft)

        power = np.square(np.abs(complex_fft))
        active_power = power[:, self.active_bin_slice]
        if self.config.plate_channels:
            # Pool before filtering. A quiet/dead microphone cannot dominate the ratios.
            channels = self.config.plate_channels
            active_power = active_power.reshape(-1, channels, active_power.shape[1]).mean(axis=1)
        local_median = median_filter(
            active_power,
            size=(1, self.whitening_window_bins),
            mode="nearest",
        )
        self._whitened_psd.fill(0.0)
        whitened = active_power / np.maximum(
            local_median,
            max(self.config.numerical_epsilon, np.finfo(np.float32).tiny),
        )
        if self.config.plate_channels:
            self._whitened_psd[:, self.active_bin_slice] = np.median(whitened, axis=0)[None]
        else:
            self._whitened_psd[:, self.active_bin_slice] = whitened
        return complex_fft, self._whitened_psd

    def _detect_harmonic_comb(
        self, whitened_psd: np.ndarray
    ) -> tuple[float, np.ndarray, float]:
        """Vector-score integer harmonic comb candidates in the configured BPF band."""
        psd = np.asarray(whitened_psd, dtype=np.float32)
        expected_shape = (self.config.array_channels, self.frequency_bins_hz.size)
        if psd.shape != expected_shape:
            raise ValueError(f"whitened_psd must have shape {expected_shape}; got {psd.shape}")

        channel_mean = psd.mean(axis=0)
        candidate_bins = self.bpf_bin_indices
        candidate_frequencies = self.frequency_bins_hz[candidate_bins]
        bin_spacing_hz = self.frequency_bins_hz[1] - self.frequency_bins_hz[0]
        harmonic_numbers = np.arange(1, self.config.max_harmonics + 1, dtype=np.float32)
        harmonic_frequencies = candidate_frequencies[:, None] * harmonic_numbers[None, :]
        harmonic_bins = np.rint(harmonic_frequencies / bin_spacing_hz).astype(np.intp)
        harmonic_bins = np.clip(harmonic_bins, 0, self.frequency_bins_hz.size - 1)
        harmonic_is_active = (
            (harmonic_frequencies >= self.config.active_band_hz[0])
            & (harmonic_frequencies <= self.config.active_band_hz[1])
        )

        relative_power = channel_mean[harmonic_bins]
        excess_power = np.maximum(
            relative_power - self.config.whitening_reference_ratio, np.float32(0.0)
        )
        harmonic_weights = np.reciprocal(harmonic_numbers)
        if self.config.plate_channels:
            # A single loud motor line should not beat several genuine harmonics.
            excess_power = np.log1p(np.minimum(excess_power, 30.0))
            harmonic_weights = np.sqrt(harmonic_weights)
        weighted_support = harmonic_is_active * harmonic_weights[None, :]
        weight_sum = np.maximum(
            weighted_support.sum(axis=1), self.config.numerical_epsilon
        )
        comb_snr = (excess_power * weighted_support).sum(axis=1) / weight_sum

        best_candidate = int(np.argmax(comb_snr))
        left_snr = np.concatenate((comb_snr[:1], comb_snr[:-1]))
        right_snr = np.concatenate((comb_snr[1:], comb_snr[-1:]))
        curvature = left_snr - np.float32(2.0) * comb_snr + right_snr
        sub_bin_offset = np.divide(
            np.float32(0.5) * (left_snr - right_snr),
            curvature,
            out=np.zeros_like(comb_snr),
            where=np.abs(curvature) > self.config.numerical_epsilon,
        )
        candidate_positions = np.arange(comb_snr.size)
        interior = (candidate_positions > 0) & (candidate_positions < comb_snr.size - 1)
        sub_bin_offset *= interior
        sub_bin_offset = np.clip(
            sub_bin_offset,
            -self.config.frequency_bin_fraction_limit,
            self.config.frequency_bin_fraction_limit,
        )
        f0_hz = float(
            candidate_frequencies[best_candidate]
            + sub_bin_offset[best_candidate] * bin_spacing_hz
        )
        f0_hz = float(np.clip(f0_hz, *self.config.bpf_range_hz))
        selected_harmonic_frequencies = f0_hz * harmonic_numbers
        selected_harmonic_bins = np.rint(
            selected_harmonic_frequencies / bin_spacing_hz
        ).astype(np.intp)
        selected_harmonic_bins = np.clip(
            selected_harmonic_bins, 0, self.frequency_bins_hz.size - 1
        )
        selected_active = (
            (selected_harmonic_frequencies >= self.config.active_band_hz[0])
            & (selected_harmonic_frequencies <= self.config.active_band_hz[1])
        )
        has_fundamental_support = comb_snr[best_candidate] > self.config.numerical_epsilon
        if self.config.plate_channels:
            # Within one FFT bin, allow for rotor drift and rounding of higher orders.
            nearby = np.clip(selected_harmonic_bins[:, None] + [-1,0,1], 0, channel_mean.size-1)
            selected_harmonic_bins = nearby[np.arange(len(nearby)), channel_mean[nearby].argmax(1)]
            selected_active &= channel_mean[selected_harmonic_bins] >= 1.65
            has_fundamental_support &= np.count_nonzero(selected_active) >= 3
        selected_active &= has_fundamental_support
        active_harmonic_bins = selected_harmonic_bins[selected_active]
        f0_hz *= float(has_fundamental_support)
        score = comb_snr[best_candidate] / (
            comb_snr[best_candidate]
            + max(self.config.harmonic_score_scale, self.config.numerical_epsilon)
        )
        return f0_hz, active_harmonic_bins.astype(np.intp, copy=False), float(score)

    def _evaluate_rpm_stability(self, f0_hz: float) -> float:
        """Return a smooth normalized score from recent relative fundamental jitter."""
        f0 = float(f0_hz)
        if not np.isfinite(f0) or f0 <= self.config.numerical_epsilon:
            self.reset()
            return float(self.config.no_fundamental_score)
        self._f0_history.append(f0)
        if len(self._f0_history) < 2:
            return float(self.config.rpm_cold_start_score)

        recent_f0 = np.fromiter(self._f0_history, dtype=np.float64)
        relative_jitter_pct = (
            np.abs(np.diff(recent_f0))
            / np.maximum(recent_f0[:-1], self.config.numerical_epsilon)
            * self.config.percent_scale
        )
        jitter_pct = float(np.median(relative_jitter_pct))
        lower_pct, upper_pct = self.config.jitter_bounds_pct
        transition = self.config.jitter_transition_pct
        lower_score = expit((jitter_pct - lower_pct) / transition)
        upper_score = expit((upper_pct - jitter_pct) / transition)
        return float(lower_score * upper_score)

    def _localize_3d(
        self,
        complex_fft: np.ndarray,
        harmonic_bins: np.ndarray,
    ) -> tuple[float, float, float | None, float, bool]:
        """Estimate direction, calibrated range, and array coherence."""
        spectrum = np.asarray(complex_fft)
        if spectrum.ndim != 2 or spectrum.shape[0] != self.config.array_channels:
            raise ValueError("complex_fft must have shape (array_channels, frequency_bins)")
        if spectrum.shape[1] != self.frequency_bins_hz.size:
            raise ValueError("complex_fft frequency axis does not match the configured frame")

        raw_bins = np.asarray(harmonic_bins)
        if raw_bins.dtype == np.bool_:
            if raw_bins.size != self.frequency_bins_hz.size:
                raise ValueError("a harmonic-bin mask must match the full rFFT axis")
            bins = np.flatnonzero(raw_bins)
        else:
            bins = np.unique(raw_bins.astype(np.intp, copy=False).reshape(-1))
            bins = bins[(bins >= 0) & (bins < self.frequency_bins_hz.size)]

        range_bins = bins[self.active_mask[bins]]
        distance_m: float | None = None
        source_level = self.config.source_level_db_spl_at_1m
        if source_level is not None and range_bins.size:
            line_power = np.abs(spectrum[:, range_bins]).astype(np.float64) ** 2
            received_rms_pa = np.sqrt(
                self.config.one_sided_energy_factor
                * np.mean(np.sum(line_power, axis=1), dtype=np.float64)
            ) / self.hann_window_sum
            received_level_db_spl = self.config.pressure_db_factor * np.log10(
                max(received_rms_pa, self.config.numerical_epsilon)
                / self.config.pressure_reference_pa
            )
            target_loss_db = float(source_level - received_level_db_spl)
            loss_curve_db = np.mean(
                self.range_loss_lut_db[:, range_bins], axis=1, dtype=np.float64
            )
            distance_m = float(
                np.interp(target_loss_db, loss_curve_db, self.range_distance_grid_m)
            )

        beam_positions = np.searchsorted(self.beamform_bin_indices, bins)
        if self.beamform_bin_indices.size:
            within_lookup = beam_positions < self.beamform_bin_indices.size
            safe_positions = np.minimum(beam_positions, self.beamform_bin_indices.size - 1)
            within_lookup &= self.beamform_bin_indices[safe_positions] == bins
        else:
            within_lookup = np.zeros(bins.shape, dtype=bool)
        spatial_bins = bins[within_lookup]
        self._spatial_diagnostics = {}
        if spatial_bins.size == 0:
            self._maps = None
            return (
                float(self.azimuths_deg[0]),
                float(self.elevations_deg[0]),
                distance_m,
                0.0,
                False,
            )

        channels = self.config.plate_channels or self.config.array_channels
        plates = self.config.array_channels // channels
        # Delay-and-sum within each plate. Sum powers across unsynchronised clocks.
        x = spectrum[:, spatial_bins].reshape(plates, channels, -1)
        phase = self.steering_delays_s.reshape(-1, plates, channels, 1) * (
            -np.float32(2*np.pi) * self.frequency_bins_hz[spatial_bins])
        weights = np.empty(phase.shape, dtype=np.complex64)
        np.cos(phase, out=weights.real)
        np.sin(phase, out=weights.imag)
        response = np.einsum("dpmk,pmk->dpk", weights, x)
        energy = channels * np.sum(np.abs(x)**2, axis=1)
        power = np.abs(response)**2
        if self.config.plate_channels:
            # Per-line normalization keeps the loudest low tone from dominating.
            maps = power / np.maximum(energy[None], self.config.numerical_epsilon)
            current = maps.mean(axis=2)
            if self._maps is not None:
                current = .55*current + .45*self._maps
            self._maps = current
            directional_coherence = current.mean(axis=1)
        else:
            directional_coherence = power.sum(axis=(1,2)) / (energy.sum()+self.config.numerical_epsilon)
        directional_coherence = directional_coherence.reshape(len(self.azimuths_deg), -1)
        flat_best = int(np.argmax(directional_coherence))
        azimuth_index, elevation_index = np.unravel_index(
            flat_best, directional_coherence.shape
        )
        coherence = float(
            np.clip(
                directional_coherence[azimuth_index, elevation_index],
                *self.config.normalized_score_bounds,
            )
        )
        coherent_gain_ratio = coherence * channels
        spatial_valid = bool(coherent_gain_ratio >= self.config.coherence_threshold)
        azimuth = float(self.azimuths_deg[azimuth_index])
        elevation = float(self.elevations_deg[elevation_index])
        if self.config.plate_channels:
            a = np.deg2rad(self.azimuths_deg[:, None]-azimuth)
            e = np.deg2rad(self.elevations_deg[None,:])
            v = np.deg2rad(elevation)
            dot = np.sin(e)*np.sin(v)+np.cos(e)*np.cos(v)*np.cos(a)
            other = directional_coherence[dot < np.cos(np.deg2rad(35.))]
            contrast = coherence/max(float(other.max(initial=0)),1e-8)
            at_peak = current[flat_best]
            support = int(np.sum((at_peak*channels >= self.config.coherence_threshold) &
                                 (at_peak >= .65*current.max(axis=0))))
            self._spatial_diagnostics = dict(contrast=float(contrast), supporting_plates=support,
                                             spatial_lines=int(spatial_bins.size))
            spatial_valid &= support >= 2 and contrast >= 1.1 and spatial_bins.size >= 2
            spatial_valid &= -15 < elevation < 85
            # Refine a peak inside one grid cell. Azimuth wraps, elevation does not.
            def offset(a, b, c):
                den = 2*(2*float(b)-float(a)-float(c))
                return float(np.clip((float(c)-float(a))/den, -.5, .5)) if den > 1e-8 else 0.
            if spatial_valid:
                i, j = azimuth_index, elevation_index
                g = directional_coherence
                if self.config.azimuth_bounds_deg == (0.,360.):
                    azimuth = (azimuth + self.config.azimuth_step_deg*offset(
                        g[i-1,j], g[i,j], g[(i+1)%len(g),j])) % 360
                if 0 < j < g.shape[1]-1:
                    elevation += self.config.elevation_step_deg*offset(g[i,j-1],g[i,j],g[i,j+1])
        return (
            azimuth,
            elevation,
            distance_m,
            coherence,
            spatial_valid,
        )
