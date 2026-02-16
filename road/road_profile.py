"""
노면 프로파일 생성기
- ISO 8608 PSD 기반 랜덤 노면
- 이벤트 노면 (범프, 조인트 등)
"""

import numpy as np
from dataclasses import dataclass


# ISO 8608 노면 등급별 PSD 레벨 [m³/cycle] at Ω₀ = 0.1 cycle/m
ISO8608_PSD = {
    'A': 1e-6,      # 매우 양호 (고속도로)
    'B': 4e-6,      # 양호 (일반도로)
    'C': 16e-6,     # 보통 (도심도로)
    'D': 64e-6,     # 불량
    'E': 256e-6,    # 매우 불량
}


@dataclass
class RoadProfile:
    """노면 프로파일"""
    distance_m: np.ndarray      # 거리 [m]
    elevation_m: np.ndarray     # 높이 [m]
    time_s: np.ndarray          # 시간 [s]
    velocity_m_s: float         # 주행 속도 [m/s]
    road_class: str             # ISO 8608 등급
    description: str = ""


def generate_iso8608_road(road_class: str = 'B',
                          velocity_kmh: float = 80.0,
                          duration_s: float = 10.0,
                          dt_s: float = 0.001,
                          seed: int = 42) -> RoadProfile:
    """
    ISO 8608 PSD 기반 랜덤 노면 프로파일 생성

    Parameters:
        road_class: 'A' ~ 'E'
        velocity_kmh: 주행 속도 [km/h]
        duration_s: 시뮬레이션 시간 [s]
        dt_s: 시간 스텝 [s]
        seed: 난수 시드

    Returns:
        RoadProfile
    """
    rng = np.random.default_rng(seed)

    v = velocity_kmh / 3.6  # m/s
    N = int(duration_s / dt_s)
    t = np.arange(N) * dt_s
    distance = v * t  # 주행 거리

    # 공간 주파수 범위
    dx = v * dt_s  # 공간 분해능 [m]
    total_length = v * duration_s

    # FFT 기반 생성
    n_fft = N
    df_spatial = 1.0 / total_length  # 공간 주파수 분해능 [cycle/m]

    # 공간 주파수 배열 (양의 주파수만)
    omega = np.arange(1, n_fft // 2 + 1) * df_spatial  # cycle/m

    # ISO 8608 PSD: S(Ω) = S(Ω₀) × (Ω/Ω₀)^(-w)
    omega_0 = 0.1  # cycle/m
    w = 2  # 지수 (일반적)
    S_omega0 = ISO8608_PSD.get(road_class.upper(), ISO8608_PSD['B'])

    S = S_omega0 * (omega / omega_0) ** (-w)

    # 진폭 스펙트럼
    amplitude = np.sqrt(2 * S * df_spatial)

    # 랜덤 위상
    phase = rng.uniform(0, 2 * np.pi, len(omega))

    # 시간 영역 합성 (IFFT 대용: 직접 합성 — 정확한 PSD 보장)
    elevation = np.zeros(N)
    for i in range(len(omega)):
        freq_time = omega[i] * v  # 시간 주파수 [Hz]
        elevation += amplitude[i] * np.sin(2 * np.pi * freq_time * t + phase[i])

    return RoadProfile(
        distance_m=distance,
        elevation_m=elevation,
        time_s=t,
        velocity_m_s=v,
        road_class=road_class,
        description=f"ISO 8608 Class {road_class}, {velocity_kmh:.0f} km/h"
    )


def generate_iso8608_road_fft(road_class: str = 'B',
                               velocity_kmh: float = 80.0,
                               duration_s: float = 10.0,
                               dt_s: float = 0.001,
                               seed: int = 42) -> RoadProfile:
    """
    FFT 기반 ISO 8608 랜덤 노면 생성
    """
    rng = np.random.default_rng(seed)

    v = velocity_kmh / 3.6
    N = int(duration_s / dt_s)
    t = np.arange(N) * dt_s
    distance = v * t

    # 공간 영역에서 생성 후 시간 변환
    total_length = v * duration_s   # 총 주행 거리 [m]
    dx = v * dt_s                    # 공간 분해능 [m]

    # 공간 주파수
    n_spatial = N
    omega = np.fft.rfftfreq(n_spatial, d=dx)  # [cycle/m]
    d_omega = omega[1] - omega[0] if len(omega) > 1 else 1.0

    # ISO 8608 PSD
    omega_0 = 0.1  # cycle/m
    S_omega0 = ISO8608_PSD.get(road_class.upper(), ISO8608_PSD['B'])

    S = np.zeros_like(omega)
    mask = omega > 1e-6
    S[mask] = S_omega0 * (omega[mask] / omega_0) ** (-2)

    # 고주파 cutoff (수치 안정)
    cutoff = 3.0  # cycle/m
    S[omega > cutoff] *= np.exp(-((omega[omega > cutoff] - cutoff) / 0.5) ** 2)

    # 스펙트럼 진폭: A(k) = sqrt(S(k) * d_omega) for one-sided PSD
    amplitude = np.sqrt(S * d_omega)

    # 랜덤 위상으로 복소 스펙트럼
    phase = rng.uniform(0, 2 * np.pi, len(amplitude))
    spectrum = amplitude * np.exp(1j * phase)
    spectrum[0] = 0  # DC = 0

    # IRFFT → 공간 영역 프로파일
    elevation = np.fft.irfft(spectrum, n=n_spatial) * n_spatial

    return RoadProfile(
        distance_m=distance,
        elevation_m=elevation,
        time_s=t,
        velocity_m_s=v,
        road_class=road_class,
        description=f"ISO 8608 Class {road_class} (FFT), {velocity_kmh:.0f} km/h"
    )


def generate_bump(bump_type: str = 'half_sine',
                  height_mm: float = 30.0,
                  length_mm: float = 300.0,
                  velocity_kmh: float = 30.0,
                  dt_s: float = 0.001,
                  pre_post_s: float = 1.0) -> RoadProfile:
    """
    이벤트 노면 (범프) 생성

    bump_type: 'half_sine', 'rectangular', 'trapezoidal', 'pothole'
    """
    v = velocity_kmh / 3.6  # m/s
    h = height_mm / 1000.0  # m
    L = length_mm / 1000.0  # m

    # 범프 통과 시간
    t_bump = L / v if v > 0 else 0.1

    # 전체 시간
    total_t = 2 * pre_post_s + t_bump
    N = int(total_t / dt_s)
    t = np.arange(N) * dt_s
    distance = v * t

    elevation = np.zeros(N)

    # 범프 시작/종료 인덱스
    i_start = int(pre_post_s / dt_s)
    i_end = i_start + int(t_bump / dt_s)
    i_end = min(i_end, N)

    n_bump = i_end - i_start

    if bump_type == 'half_sine':
        x = np.linspace(0, np.pi, n_bump)
        elevation[i_start:i_end] = h * np.sin(x)

    elif bump_type == 'rectangular':
        elevation[i_start:i_end] = h

    elif bump_type == 'trapezoidal':
        ramp = max(1, n_bump // 5)
        elevation[i_start:i_start + ramp] = np.linspace(0, h, ramp)
        elevation[i_start + ramp:i_end - ramp] = h
        elevation[i_end - ramp:i_end] = np.linspace(h, 0, ramp)

    elif bump_type == 'pothole':
        x = np.linspace(0, np.pi, n_bump)
        elevation[i_start:i_end] = -h * np.sin(x)  # 음의 높이

    return RoadProfile(
        distance_m=distance,
        elevation_m=elevation,
        time_s=t,
        velocity_m_s=v,
        road_class='event',
        description=f"{bump_type} bump, H={height_mm}mm, L={length_mm}mm, V={velocity_kmh}km/h"
    )


def generate_speed_bump(velocity_kmh: float = 20.0,
                        dt_s: float = 0.001) -> RoadProfile:
    """과속방지턱 (전형적 규격)"""
    return generate_bump(
        bump_type='half_sine',
        height_mm=60.0,
        length_mm=3600.0,  # 3.6m 표준
        velocity_kmh=velocity_kmh,
        dt_s=dt_s,
        pre_post_s=1.5,
    )


def generate_expansion_joint(velocity_kmh: float = 60.0,
                              gap_mm: float = 30.0,
                              step_mm: float = 10.0,
                              dt_s: float = 0.001) -> RoadProfile:
    """교량 신축이음부"""
    v = velocity_kmh / 3.6
    gap_m = gap_mm / 1000.0
    step_m = step_mm / 1000.0

    pre_post_s = 1.0
    t_gap = gap_m / v if v > 0 else 0.01
    total_t = 2 * pre_post_s + t_gap
    N = int(total_t / dt_s)
    t = np.arange(N) * dt_s
    distance = v * t
    elevation = np.zeros(N)

    i_start = int(pre_post_s / dt_s)
    i_gap = max(1, int(t_gap / dt_s))

    # 스텝 다운 → 갭 → 스텝 업
    elevation[i_start:i_start + i_gap // 2] = -step_m
    elevation[i_start + i_gap // 2:i_start + i_gap] = step_m * 0.5

    return RoadProfile(
        distance_m=distance,
        elevation_m=elevation,
        time_s=t,
        velocity_m_s=v,
        road_class='event',
        description=f"Expansion joint, gap={gap_mm}mm, step={step_mm}mm"
    )


def generate_combined_road(road_class: str = 'B',
                           velocity_kmh: float = 60.0,
                           duration_s: float = 20.0,
                           dt_s: float = 0.001,
                           events: list = None,
                           seed: int = 42) -> RoadProfile:
    """
    랜덤 노면 위에 이벤트를 중첩한 복합 노면

    events: [{'type': 'half_sine', 'time_s': 5.0, 'height_mm': 30, 'length_mm': 300}, ...]
    """
    # 기본 랜덤 노면
    base = generate_iso8608_road_fft(
        road_class=road_class,
        velocity_kmh=velocity_kmh,
        duration_s=duration_s,
        dt_s=dt_s,
        seed=seed,
    )

    if events is None:
        return base

    v = velocity_kmh / 3.6

    for evt in events:
        t_start = evt.get('time_s', 5.0)
        h = evt.get('height_mm', 30.0) / 1000.0
        L = evt.get('length_mm', 300.0) / 1000.0
        evt_type = evt.get('type', 'half_sine')

        t_dur = L / v if v > 0 else 0.1
        i_start = int(t_start / dt_s)
        i_end = min(i_start + int(t_dur / dt_s), len(base.elevation_m))
        n = i_end - i_start

        if n <= 0:
            continue

        if evt_type == 'half_sine':
            x = np.linspace(0, np.pi, n)
            base.elevation_m[i_start:i_end] += h * np.sin(x)
        elif evt_type == 'pothole':
            x = np.linspace(0, np.pi, n)
            base.elevation_m[i_start:i_end] -= h * np.sin(x)
        elif evt_type == 'step':
            base.elevation_m[i_start:i_end] += h

    base.description += f" + {len(events)} events"
    return base
