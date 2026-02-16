"""
스프링 & 댐퍼 모델
- 선형/비선형 스프링
- 비대칭 댐퍼 (압축/리바운드)
- 범프스톱
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class SpringModel:
    """선형 또는 다단 스프링"""
    rate_N_per_mm: float = 28.0
    free_length_mm: float = 350.0
    preload_mm: float = 30.0

    # 범프스톱
    bumpstop_gap_mm: float = 60.0       # 범프스톱 시작까지 간격
    bumpstop_rate_N_per_mm: float = 150.0

    # 리바운드 스톱
    rebound_stop_gap_mm: float = 70.0
    rebound_stop_rate_N_per_mm: float = 200.0

    def force(self, compression_mm: float) -> float:
        """
        스프링력 계산
        compression_mm > 0: 압축 (범프), < 0: 리바운드
        returns: Force [N] (양수 = 반발력)
        """
        # 기본 스프링력
        f = self.rate_N_per_mm * (compression_mm + self.preload_mm)

        # 범프스톱
        if compression_mm > self.bumpstop_gap_mm:
            excess = compression_mm - self.bumpstop_gap_mm
            # 프로그레시브 (3차)
            f += self.bumpstop_rate_N_per_mm * excess * (1.0 + 0.05 * excess)

        # 리바운드 스톱
        if compression_mm < -self.rebound_stop_gap_mm:
            excess = abs(compression_mm) - self.rebound_stop_gap_mm
            f -= self.rebound_stop_rate_N_per_mm * excess * (1.0 + 0.05 * excess)

        return f


@dataclass
class DamperModel:
    """비대칭 감쇠 댐퍼"""
    compression_Ns_per_mm: float = 1.5      # 압축 감쇠
    rebound_Ns_per_mm: float = 4.0          # 리바운드 감쇠

    # 블로오프 (고속 감쇠 감소)
    blowoff_velocity_mm_s: float = 200.0
    blowoff_ratio: float = 0.4              # 블로오프 후 감쇠비

    def force(self, velocity_mm_s: float) -> float:
        """
        댐퍼력 계산
        velocity_mm_s > 0: 압축, < 0: 리바운드
        returns: Force [N] (속도 반대 방향)
        """
        if velocity_mm_s >= 0:
            # 압축
            c = self.compression_Ns_per_mm
            if velocity_mm_s > self.blowoff_velocity_mm_s:
                # 블로오프 구간
                f_blowoff = c * self.blowoff_velocity_mm_s
                excess_v = velocity_mm_s - self.blowoff_velocity_mm_s
                f = f_blowoff + c * self.blowoff_ratio * excess_v
            else:
                f = c * velocity_mm_s
        else:
            # 리바운드
            c = self.rebound_Ns_per_mm
            v_abs = abs(velocity_mm_s)
            if v_abs > self.blowoff_velocity_mm_s:
                f_blowoff = c * self.blowoff_velocity_mm_s
                excess_v = v_abs - self.blowoff_velocity_mm_s
                f = -(f_blowoff + c * self.blowoff_ratio * excess_v)
            else:
                f = -c * v_abs

        return f

    def effective_damping(self, velocity_mm_s: float) -> float:
        """현재 속도에서의 유효 감쇠 계수 [Ns/mm]"""
        if abs(velocity_mm_s) < 1e-6:
            return (self.compression_Ns_per_mm + self.rebound_Ns_per_mm) / 2.0
        return abs(self.force(velocity_mm_s) / velocity_mm_s)
