"""
Compliance 해석 모듈
- 부시 세트 기반 휠센터 Compliance 매트릭스 산출
- 가상 K&C Compliance 시험 시뮬레이션
- 횡력, 종력, 얼라이닝 토크 인가 시 휠 거동 예측
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ComplianceResult:
    """Compliance 시험 결과"""
    # 입력 하중
    forces_N: np.ndarray

    # 횡방향 (Lateral)
    lateral_deflection_mm: np.ndarray
    camber_compliance_deg: np.ndarray
    toe_compliance_deg: np.ndarray

    # 종방향 (Longitudinal)
    longitudinal_deflection_mm: np.ndarray
    longitudinal_steer_deg: np.ndarray

    # 핵심 지표 (선형 기울기)
    lateral_stiffness_N_per_mm: float = 0.0
    longitudinal_stiffness_N_per_mm: float = 0.0
    camber_compliance_deg_per_kN: float = 0.0
    toe_compliance_deg_per_kN: float = 0.0
    longitudinal_steer_deg_per_kN: float = 0.0


class ComplianceAnalyzer:
    """
    부시 기반 Compliance 해석기

    원리:
    1. 각 부시의 compliance를 로컬 좌표계에서 계산
    2. Jacobian 변환으로 휠센터 기준으로 변환
    3. 모든 부시의 compliance를 합산
    4. 외력 인가 시 휠 변위/회전 계산
    """

    def __init__(self, bushing_set, hardpoints: dict, topology: str = 'macpherson'):
        """
        bushing_set: BushingSetMacPherson 또는 BushingSetMultiLink
        hardpoints: 하드포인트 dict
        """
        self.bushings = bushing_set
        self.hp = {k: np.array(v, dtype=float) for k, v in hardpoints.items()}
        self.topology = topology
        self.wc = self.hp['wheel_center']

        # Compliance 매트릭스 계산
        self.C_wheel = self._compute_wheel_compliance_matrix()

    def _compute_wheel_compliance_matrix(self) -> np.ndarray:
        """
        휠센터 기준 6x6 Compliance 매트릭스

        C_wheel = Σ (J_i^T @ C_local_i @ J_i)

        J_i: i번째 부시 → 휠센터 Jacobian (6x6)
        C_local_i: i번째 부시 로컬 Compliance (6x6)
        """
        C_total = np.zeros((6, 6))

        for bush in self.bushings.all_bushings():
            C_local = bush.compliance_matrix_6dof()
            J = self._bushing_to_wheel_jacobian(bush.location)
            # C_wheel += J^T @ C_local @ J
            C_total += J.T @ C_local @ J

        return C_total

    def _bushing_to_wheel_jacobian(self, bush_location: np.ndarray) -> np.ndarray:
        """
        부시 위치 → 휠센터 변환 Jacobian

        부시 변위가 휠센터에 미치는 영향 (레버 암 효과)
        """
        r = self.wc - bush_location  # 레버 암 벡터 [mm]

        # Skew-symmetric (mm 단위)
        S = np.array([
            [0, -r[2], r[1]],
            [r[2], 0, -r[0]],
            [-r[1], r[0], 0]
        ]) / 1000.0  # mm → m 정규화 (회전-병진 커플링 스케일)

        J = np.eye(6)
        J[3:6, 0:3] = S

        return J

    def run_lateral_force_test(self, force_range_N=(-5000, 5000),
                                steps=51) -> ComplianceResult:
        """횡력(Fy) 인가 Compliance 시험"""
        forces = np.linspace(force_range_N[0], force_range_N[1], steps)

        lat_defl = np.zeros(steps)
        camber_comp = np.zeros(steps)
        toe_comp = np.zeros(steps)

        for i, F_lat in enumerate(forces):
            # 6-DOF 힘: [Fx, Fy, Fz, Mx, My, Mz]
            F_vec = np.array([0, F_lat, 0, 0, 0, 0], dtype=float)
            disp = self.C_wheel @ F_vec  # [dx, dy, dz, rx, ry, rz]

            lat_defl[i] = disp[1]           # Y 변위 [mm]
            camber_comp[i] = np.degrees(disp[3])  # rx → camber
            toe_comp[i] = np.degrees(disp[5])     # rz → toe

        # 핵심 지표 (선형 구간 기울기)
        mid = steps // 2
        d_idx = max(1, steps // 10)

        lat_stiff = self._linear_slope(forces, lat_defl, mid, d_idx)
        cam_per_kN = self._linear_slope_per_kN(forces, camber_comp, mid, d_idx)
        toe_per_kN = self._linear_slope_per_kN(forces, toe_comp, mid, d_idx)

        return ComplianceResult(
            forces_N=forces,
            lateral_deflection_mm=lat_defl,
            camber_compliance_deg=camber_comp,
            toe_compliance_deg=toe_comp,
            longitudinal_deflection_mm=np.zeros(steps),
            longitudinal_steer_deg=np.zeros(steps),
            lateral_stiffness_N_per_mm=lat_stiff,
            camber_compliance_deg_per_kN=cam_per_kN,
            toe_compliance_deg_per_kN=toe_per_kN,
        )

    def run_longitudinal_force_test(self, force_range_N=(-3000, 3000),
                                     steps=51) -> ComplianceResult:
        """종력(Fx) 인가 Compliance 시험"""
        forces = np.linspace(force_range_N[0], force_range_N[1], steps)

        long_defl = np.zeros(steps)
        long_steer = np.zeros(steps)
        lat_defl = np.zeros(steps)
        camber_comp = np.zeros(steps)
        toe_comp = np.zeros(steps)

        for i, F_long in enumerate(forces):
            F_vec = np.array([F_long, 0, 0, 0, 0, 0], dtype=float)
            disp = self.C_wheel @ F_vec

            long_defl[i] = disp[0]
            long_steer[i] = np.degrees(disp[5])  # rz → toe (종력에 의한 스티어)
            lat_defl[i] = disp[1]
            camber_comp[i] = np.degrees(disp[3])
            toe_comp[i] = np.degrees(disp[5])

        mid = steps // 2
        d_idx = max(1, steps // 10)

        long_stiff = self._linear_slope(forces, long_defl, mid, d_idx)
        long_steer_kN = self._linear_slope_per_kN(forces, long_steer, mid, d_idx)

        return ComplianceResult(
            forces_N=forces,
            lateral_deflection_mm=lat_defl,
            camber_compliance_deg=camber_comp,
            toe_compliance_deg=toe_comp,
            longitudinal_deflection_mm=long_defl,
            longitudinal_steer_deg=long_steer,
            longitudinal_stiffness_N_per_mm=long_stiff,
            longitudinal_steer_deg_per_kN=long_steer_kN,
        )

    def run_aligning_torque_test(self, torque_range_Nm=(-200, 200),
                                  steps=41):
        """얼라이닝 토크(Mz) 인가 시험"""
        torques = np.linspace(torque_range_Nm[0], torque_range_Nm[1], steps)

        steer_angle = np.zeros(steps)

        for i, Mz in enumerate(torques):
            F_vec = np.array([0, 0, 0, 0, 0, Mz * 1000], dtype=float)  # Nm → N·mm
            disp = self.C_wheel @ F_vec
            steer_angle[i] = np.degrees(disp[5])

        return {
            'torques_Nm': torques,
            'steer_angle_deg': steer_angle,
        }

    def get_effective_rates(self, spring_rate, damper_comp, damper_reb,
                            motion_ratio: float) -> dict:
        """
        등가 파라미터 산출 (승차감 모델용)

        effective_rate = component_rate × MR² + bushing_compliance_correction
        """
        mr2 = motion_ratio ** 2

        # 등가 휠 레이트
        eff_spring_rate = spring_rate * mr2

        # 부시에 의한 유효 강성 감소
        # C_wheel의 ZZ 성분이 수직 compliance
        c_zz = self.C_wheel[2, 2]  # mm/N
        if c_zz > 0:
            bush_vertical_stiffness = 1.0 / c_zz  # N/mm
        else:
            bush_vertical_stiffness = float('inf')

        # 직렬 스프링: 1/k_eff = 1/k_spring + 1/k_bush
        if bush_vertical_stiffness < float('inf') and eff_spring_rate > 0:
            eff_wheel_rate_with_bush = 1.0 / (
                1.0 / eff_spring_rate + 1.0 / bush_vertical_stiffness
            )
        else:
            eff_wheel_rate_with_bush = eff_spring_rate

        # 등가 감쇠
        eff_damping_comp = damper_comp * mr2
        eff_damping_reb = damper_reb * mr2

        return {
            'effective_spring_rate_N_per_mm': eff_spring_rate,
            'effective_wheel_rate_with_bush_N_per_mm': eff_wheel_rate_with_bush,
            'bush_vertical_stiffness_N_per_mm': bush_vertical_stiffness,
            'bush_reduction_pct': (
                (1 - eff_wheel_rate_with_bush / eff_spring_rate) * 100
                if eff_spring_rate > 0 else 0
            ),
            'effective_damping_comp_Ns_per_mm': eff_damping_comp,
            'effective_damping_reb_Ns_per_mm': eff_damping_reb,
            'motion_ratio': motion_ratio,
        }

    def _linear_slope(self, x, y, mid, d_idx):
        """선형 구간 기울기 (N/mm)"""
        dy = y[mid + d_idx] - y[mid - d_idx]
        dx = x[mid + d_idx] - x[mid - d_idx]
        if abs(dy) < 1e-12:
            return 0.0
        return dx / dy

    def _linear_slope_per_kN(self, x, y, mid, d_idx):
        """기울기 (deg/kN)"""
        dy = y[mid + d_idx] - y[mid - d_idx]
        dx = (x[mid + d_idx] - x[mid - d_idx]) / 1000.0  # N → kN
        if abs(dx) < 1e-12:
            return 0.0
        return dy / dx
