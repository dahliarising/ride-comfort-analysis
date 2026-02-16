"""
부시(Bushing) 모델
- 6-DOF 강성/감쇠
- 비선형 하드닝
- 주파수 의존 특성 (옵션)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BushingProperties:
    """단일 부시의 물성"""
    name: str
    location: np.ndarray          # [x, y, z] mm

    # 선형 강성 [N/mm]
    k_axial: float = 200.0
    k_radial_y: float = 800.0
    k_radial_z: float = 800.0

    # 회전 강성 [Nm/deg]
    k_torsional: float = 50.0
    k_conical_y: float = 30.0
    k_conical_z: float = 30.0

    # 감쇠 [N·s/mm]
    c_axial: float = 5.0
    c_radial_y: float = 15.0
    c_radial_z: float = 15.0

    # 비선형 하드닝
    hardening_disp_mm: float = 5.0
    hardening_factor: float = 3.0

    # 주파수 의존성
    freq_dependent: bool = False
    k_dynamic_ratio: float = 1.3
    loss_angle_deg: float = 8.0

    def stiffness_vector(self) -> np.ndarray:
        """[kx, ky, kz] 반환"""
        return np.array([self.k_axial, self.k_radial_y, self.k_radial_z])

    def damping_vector(self) -> np.ndarray:
        """[cx, cy, cz] 반환"""
        return np.array([self.c_axial, self.c_radial_y, self.c_radial_z])

    def force_static(self, displacement: np.ndarray) -> np.ndarray:
        """
        정적 부시 반력 (비선형 포함)
        displacement: [dx, dy, dz] mm (로컬 좌표)
        returns: [Fx, Fy, Fz] N
        """
        k = self.stiffness_vector()
        force = k * displacement

        # 하드닝
        for i in range(3):
            d = abs(displacement[i])
            if d > self.hardening_disp_mm:
                excess = d - self.hardening_disp_mm
                extra_force = k[i] * self.hardening_factor * excess
                force[i] += np.sign(displacement[i]) * extra_force

        return force

    def force_dynamic(self, displacement: np.ndarray,
                      velocity: np.ndarray,
                      freq_hz: float = 1.0) -> np.ndarray:
        """
        동적 부시 반력
        displacement: [dx, dy, dz] mm
        velocity: [vx, vy, vz] mm/s
        returns: [Fx, Fy, Fz] N
        """
        # 강성 (주파수 의존 시 보정)
        if self.freq_dependent and freq_hz > 0:
            ratio = 1.0 + (self.k_dynamic_ratio - 1.0) * min(
                np.log10(max(freq_hz, 0.1)) / np.log10(10.0), 1.5
            )
            ratio = np.clip(ratio, 1.0, self.k_dynamic_ratio * 1.5)
        else:
            ratio = 1.0

        k_eff = self.stiffness_vector() * ratio
        c_eff = self.damping_vector()

        # 비선형 강성력
        f_spring = self.force_static(displacement) * ratio
        f_damping = c_eff * velocity

        return f_spring + f_damping

    def compliance_matrix_6dof(self) -> np.ndarray:
        """6x6 Compliance 매트릭스 (로컬)"""
        k_trans = self.stiffness_vector()
        k_rot = np.array([self.k_torsional, self.k_conical_y, self.k_conical_z])
        # Nm/deg → Nm/rad 변환
        k_rot_rad = k_rot * 180.0 / np.pi

        k_full = np.concatenate([k_trans, k_rot_rad])
        # Compliance = 1/K
        c_diag = np.where(k_full > 0, 1.0 / k_full, 0.0)
        return np.diag(c_diag)


@dataclass
class BushingSetMacPherson:
    """맥퍼슨 서스펜션 부시 세트"""
    lca_front: BushingProperties
    lca_rear: BushingProperties
    strut_upper: BushingProperties
    subframe_front: BushingProperties
    subframe_rear: BushingProperties

    def all_bushings(self) -> list[BushingProperties]:
        return [self.lca_front, self.lca_rear, self.strut_upper,
                self.subframe_front, self.subframe_rear]


@dataclass
class BushingSetMultiLink:
    """멀티링크 서스펜션 부시 세트"""
    trailing_arm: BushingProperties
    upper_arm: BushingProperties
    lower_front_arm: BushingProperties
    lower_rear_arm: BushingProperties
    subframe_front: BushingProperties
    subframe_rear: BushingProperties

    def all_bushings(self) -> list[BushingProperties]:
        return [self.trailing_arm, self.upper_arm,
                self.lower_front_arm, self.lower_rear_arm,
                self.subframe_front, self.subframe_rear]


def create_bushing_from_yaml(bush_dict: dict, name: str,
                              location: np.ndarray) -> BushingProperties:
    """YAML dict에서 BushingProperties 생성"""
    return BushingProperties(
        name=name,
        location=location,
        k_axial=bush_dict.get('k_axial', 200.0),
        k_radial_y=bush_dict.get('k_radial_y', 800.0),
        k_radial_z=bush_dict.get('k_radial_z', 800.0),
        c_axial=bush_dict.get('c_axial', 5.0),
        c_radial_y=bush_dict.get('c_radial', 15.0),
        c_radial_z=bush_dict.get('c_radial', 15.0),
        hardening_disp_mm=bush_dict.get('hardening_disp_mm', 5.0),
        hardening_factor=bush_dict.get('hardening_factor', 3.0),
    )
