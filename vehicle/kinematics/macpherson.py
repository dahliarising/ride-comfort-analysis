"""
맥퍼슨 스트럿 서스펜션 키네마틱 해석

구조:
- Lower Control Arm (LCA): 2개 inner pivot → 1개 outer ball joint
- Strut: 하단(너클) → 상단(스트럿타워) — 슬라이딩 + 회전 조인트
- Tie rod: inner → outer (길이 제약)
- 너클(Knuckle)은 LCA outer + strut + tie_rod_outer로 구속

키네마틱 특성:
- 스트럿 축이 킹핀 축 역할 (상단)
- LCA outer가 킹핀 하단
- 휠 상하 운동 시 스트럿이 슬라이드하며 캠버/토 변화
"""

import numpy as np
from scipy.optimize import fsolve
from dataclasses import dataclass
from typing import Optional
import yaml


@dataclass
class MacPhersonKCResult:
    """단일 휠 트래블 위치에서의 K&C 결과"""
    wheel_travel_mm: float
    camber_deg: float
    toe_deg: float
    caster_deg: float
    track_change_mm: float
    wheel_center: np.ndarray
    strut_length_mm: float
    motion_ratio: float
    roll_center_height_mm: Optional[float]
    instant_center_yz: Optional[np.ndarray]
    scrub_radius_mm: float
    lca_outer: np.ndarray
    strut_lower: np.ndarray
    tie_rod_outer: np.ndarray
    error: Optional[str] = None


class MacPhersonKinematics:
    """맥퍼슨 스트럿 키네마틱 해석 엔진"""

    def __init__(self, hardpoints: dict):
        """
        hardpoints: YAML에서 읽은 하드포인트 dict
                    각 키 → [x, y, z] 리스트
        """
        self.hp = {k: np.array(v, dtype=float) for k, v in hardpoints.items()}
        self._compute_static_lengths()

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'MacPhersonKinematics':
        """YAML 파일에서 생성"""
        with open(yaml_path, 'r') as f:
            cfg = yaml.safe_load(f)
        return cls(cfg['hardpoints'])

    def _compute_static_lengths(self):
        """정적 위치에서의 링크 길이 계산 (제약조건의 기준값)"""
        hp = self.hp

        # LCA 링크 길이
        self.L_lca_front = np.linalg.norm(hp['LCA_outer'] - hp['LCA_front_inner'])
        self.L_lca_rear = np.linalg.norm(hp['LCA_outer'] - hp['LCA_rear_inner'])

        # LCA axis 파라미터
        self.lca_axis = hp['LCA_rear_inner'] - hp['LCA_front_inner']
        self.lca_axis_norm = self.lca_axis / np.linalg.norm(self.lca_axis)
        lca_vec_static = hp['LCA_outer'] - hp['LCA_front_inner']
        self.lca_proj_static = np.dot(lca_vec_static, self.lca_axis_norm)

        # 너클 강체 거리 (LCA_outer ↔ strut_lower ↔ tie_rod_outer ↔ wheel_center)
        self.L_knuckle_lca_strut = np.linalg.norm(hp['strut_lower'] - hp['LCA_outer'])
        self.L_knuckle_lca_tro = np.linalg.norm(hp['tie_rod_outer'] - hp['LCA_outer'])
        self.L_knuckle_strut_tro = np.linalg.norm(hp['tie_rod_outer'] - hp['strut_lower'])
        self.L_knuckle_lca_wc = np.linalg.norm(hp['wheel_center'] - hp['LCA_outer'])
        self.L_knuckle_strut_wc = np.linalg.norm(hp['wheel_center'] - hp['strut_lower'])
        self.L_knuckle_tro_wc = np.linalg.norm(hp['wheel_center'] - hp['tie_rod_outer'])

        # Tie rod 길이
        self.L_tierod = np.linalg.norm(hp['tie_rod_outer'] - hp['tie_rod_inner'])

        # 스트럿 축 방향 (정적)
        self.strut_axis_static = hp['strut_upper'] - hp['strut_lower']
        self.strut_axis_static_norm = (
            self.strut_axis_static / np.linalg.norm(self.strut_axis_static)
        )

        # 정적 스트럿 길이
        self.strut_length_static = np.linalg.norm(
            hp['strut_upper'] - hp['strut_lower']
        )

        # 타이어 반경
        self.tire_radius = np.linalg.norm(hp['wheel_center'] - hp['contact_patch'])

    def solve_position(self, wheel_travel_mm: float) -> MacPhersonKCResult:
        """
        주어진 휠 트래블에서의 모든 포인트 위치 해석

        맥퍼슨 미지수 (7개):
        - LCA_outer [3]
        - t: strut 슬라이드 파라미터 [1] (strut_lower = strut_upper + t * axis)
        - tie_rod_outer [3]

        제약조건 (7개):
        1) LCA_front → LCA_outer 거리
        2) LCA_rear → LCA_outer 거리
        3) LCA rotation plane 제약
        4) 너클 강체: LCA_outer ↔ strut_lower 거리
        5) Tie rod 길이
        6) 너클 강체: LCA_outer ↔ tie_rod_outer 거리
        7) 너클 강체: strut_lower ↔ tie_rod_outer 거리
        """
        hp = self.hp

        # strut_lower = strut_upper + t * (-axis_norm)
        # t_static = strut_length_static
        t_static = self.strut_length_static

        # 초기 추정
        lca_o_init = hp['LCA_outer'].copy()
        lca_o_init[2] += wheel_travel_mm * 0.3
        tro_init = hp['tie_rod_outer'].copy()
        tro_init[2] += wheel_travel_mm * 0.3
        t_init = t_static - wheel_travel_mm * 0.7  # 범프 시 스트럿 압축

        x0 = np.concatenate([lca_o_init, [t_init], tro_init])  # 7 unknowns

        def equations(x):
            lca_o = x[0:3]
            t_strut = x[3]
            tro = x[4:7]

            # strut_lower 계산: strut_upper에서 아래로 t만큼
            strut_l = hp['strut_upper'] - t_strut * self.strut_axis_static_norm

            eqs = np.zeros(7)

            # 1) LCA front inner → outer
            eqs[0] = np.linalg.norm(lca_o - hp['LCA_front_inner']) - self.L_lca_front

            # 2) LCA rear inner → outer
            eqs[1] = np.linalg.norm(lca_o - hp['LCA_rear_inner']) - self.L_lca_rear

            # 3) LCA rotation plane
            lca_vec = lca_o - hp['LCA_front_inner']
            eqs[2] = np.dot(lca_vec, self.lca_axis_norm) - self.lca_proj_static

            # 4) 너클: LCA_outer ↔ strut_lower
            eqs[3] = np.linalg.norm(strut_l - lca_o) - self.L_knuckle_lca_strut

            # 5) Tie rod 길이
            eqs[4] = np.linalg.norm(tro - hp['tie_rod_inner']) - self.L_tierod

            # 6) 너클: LCA_outer ↔ tie_rod_outer
            eqs[5] = np.linalg.norm(tro - lca_o) - self.L_knuckle_lca_tro

            # 7) 너클: strut_lower ↔ tie_rod_outer
            eqs[6] = np.linalg.norm(tro - strut_l) - self.L_knuckle_strut_tro

            return eqs

        try:
            sol, info, ier, msg = fsolve(equations, x0, full_output=True)
            residual = np.max(np.abs(info['fvec']))

            if ier != 1 or residual > 0.5:
                return MacPhersonKCResult(
                    wheel_travel_mm=wheel_travel_mm,
                    camber_deg=0, toe_deg=0, caster_deg=0,
                    track_change_mm=0,
                    wheel_center=hp['wheel_center'],
                    strut_length_mm=self.strut_length_static,
                    motion_ratio=0, roll_center_height_mm=None,
                    instant_center_yz=None, scrub_radius_mm=0,
                    lca_outer=hp['LCA_outer'],
                    strut_lower=hp['strut_lower'],
                    tie_rod_outer=hp['tie_rod_outer'],
                    error=f"수렴 실패: residual={residual:.4f}, msg={msg}"
                )

            lca_o = sol[0:3]
            t_strut = sol[3]
            tro = sol[4:7]
            strut_l = hp['strut_upper'] - t_strut * self.strut_axis_static_norm
            wc = self._estimate_wheel_center(lca_o, strut_l, tro)

            return self._compute_outputs(lca_o, strut_l, tro, wc, wheel_travel_mm)

        except Exception as e:
            return MacPhersonKCResult(
                wheel_travel_mm=wheel_travel_mm,
                camber_deg=0, toe_deg=0, caster_deg=0,
                track_change_mm=0,
                wheel_center=hp['wheel_center'],
                strut_length_mm=self.strut_length_static,
                motion_ratio=0, roll_center_height_mm=None,
                instant_center_yz=None, scrub_radius_mm=0,
                lca_outer=hp['LCA_outer'],
                strut_lower=hp['strut_lower'],
                tie_rod_outer=hp['tie_rod_outer'],
                error=str(e)
            )

    def _estimate_wheel_center(self, lca_o, strut_l, tro):
        """
        3개 너클 포인트로부터 wheel_center 추정
        너클 강체 조건 활용
        """
        hp = self.hp

        # 간이 방법: 정적 대비 변환 추정
        # 정적 너클 중심
        static_centroid = (hp['LCA_outer'] + hp['strut_lower'] + hp['tie_rod_outer']) / 3.0
        current_centroid = (lca_o + strut_l + tro) / 3.0

        # 변위
        delta = current_centroid - static_centroid

        # 회전 추정 (Kabsch 알고리즘 간이 버전)
        static_pts = np.array([hp['LCA_outer'], hp['strut_lower'], hp['tie_rod_outer']])
        current_pts = np.array([lca_o, strut_l, tro])

        # centroid 제거
        p_static = static_pts - static_centroid
        p_current = current_pts - current_centroid

        # 회전 매트릭스
        H = p_static.T @ p_current
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, d])
        R = Vt.T @ D @ U.T

        # wheel_center 변환
        wc_static_rel = hp['wheel_center'] - static_centroid
        wc = R @ wc_static_rel + current_centroid

        return wc

    def _compute_outputs(self, lca_o, strut_l, tro, wc, wheel_travel_mm):
        """해석 결과 계산"""
        hp = self.hp
        static_wc = hp['wheel_center']

        # 킹핀 축: LCA_outer → strut_upper (맥퍼슨 특징)
        kp_lower = lca_o
        kp_upper = hp['strut_upper']
        kp_axis = kp_upper - kp_lower
        kp_len = np.linalg.norm(kp_axis)
        kp_norm = kp_axis / kp_len if kp_len > 0 else np.array([0, 0, 1])

        # Camber: 킹핀 축의 YZ 평면 투영 각도
        # 수직(Z축)에서 Y 방향으로 기울어진 각도
        camber_rad = np.arctan2(kp_norm[1], kp_norm[2]) - np.pi / 2
        camber_deg = np.degrees(camber_rad)

        # 정적 캠버 빼기
        kp_static = hp['strut_upper'] - hp['LCA_outer']
        kp_static_n = kp_static / np.linalg.norm(kp_static)
        camber_static = np.degrees(
            np.arctan2(kp_static_n[1], kp_static_n[2]) - np.pi / 2
        )
        camber_change = camber_deg - camber_static

        # Toe: 스티어링 암 방향 기반
        # tie_rod_outer 이동에 따른 toe 변화
        steer_static = hp['tie_rod_outer'] - hp['LCA_outer']
        steer_current = tro - lca_o
        toe_change_rad = np.arctan2(steer_current[0], steer_current[1]) - \
                         np.arctan2(steer_static[0], steer_static[1])
        toe_deg = np.degrees(toe_change_rad)

        # Caster: 킹핀 축의 XZ 평면 투영
        caster_rad = np.arctan2(kp_norm[0], kp_norm[2])
        caster_deg = np.degrees(caster_rad)

        # Track change
        track_change = wc[1] - static_wc[1]

        # Strut length (current)
        strut_length = np.linalg.norm(hp['strut_upper'] - strut_l)

        # Motion ratio: dStrut / dWheel
        strut_compression = self.strut_length_static - strut_length
        if abs(wheel_travel_mm) > 0.01:
            motion_ratio = abs(strut_compression / wheel_travel_mm)
        else:
            motion_ratio = self._compute_motion_ratio_numerical()

        # Roll center (2D: rear view, Y-Z plane)
        ic = self._find_instant_center(lca_o, strut_l, hp)
        rc_height = None
        if ic is not None:
            cp_yz = np.array([wc[1], wc[2] - self.tire_radius])
            rc_height = self._roll_center_from_ic(ic, cp_yz)

        # Scrub radius: 킹핀 축이 지면과 만나는 Y 좌표 - contact patch Y
        if abs(kp_norm[2]) > 0.01:
            t_ground = -kp_lower[2] / kp_norm[2]
            kp_ground_y = kp_lower[1] + t_ground * kp_norm[1]
            scrub_radius = hp['contact_patch'][1] - kp_ground_y
        else:
            scrub_radius = 0.0

        return MacPhersonKCResult(
            wheel_travel_mm=wheel_travel_mm,
            camber_deg=camber_change,
            toe_deg=toe_deg,
            caster_deg=caster_deg,
            track_change_mm=track_change,
            wheel_center=wc,
            strut_length_mm=strut_length,
            motion_ratio=motion_ratio,
            roll_center_height_mm=rc_height,
            instant_center_yz=ic,
            scrub_radius_mm=scrub_radius,
            lca_outer=lca_o,
            strut_lower=strut_l,
            tie_rod_outer=tro,
        )

    def _find_instant_center(self, lca_o, strut_l, hp):
        """
        Instant center (YZ 평면, rear view)
        맥퍼슨: LCA line과 strut axis line의 교점
        """
        # LCA line: LCA_inner midpoint → LCA_outer (YZ 투영)
        lca_inner_mid = (hp['LCA_front_inner'] + hp['LCA_rear_inner']) / 2.0
        p1 = lca_inner_mid[[1, 2]]
        p2 = lca_o[[1, 2]]

        # Strut axis line: strut_lower → strut_upper (YZ 투영)
        p3 = strut_l[[1, 2]]
        p4 = hp['strut_upper'][[1, 2]]

        ic = self._line_intersect_2d(p1, p2, p3, p4)
        return ic

    def _line_intersect_2d(self, p1, p2, p3, p4):
        """2D 직선 교점"""
        d1 = p2 - p1
        d2 = p4 - p3
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
        return p1 + t * d1

    def _roll_center_from_ic(self, ic_yz, cp_yz):
        """IC와 contact patch를 잇는 선이 중심선(Y=0)과 만나는 Z"""
        d = cp_yz - ic_yz
        if abs(d[0]) < 1e-10:
            return ic_yz[1]
        t = -ic_yz[0] / d[0]
        return ic_yz[1] + t * d[1]

    def _compute_motion_ratio_numerical(self, delta=0.1):
        """수치 미분으로 정적 위치 부근 motion ratio"""
        try:
            r1 = self.solve_position(-delta)
            r2 = self.solve_position(delta)
            if r1.error or r2.error:
                return 0.7  # 기본값
            d_strut = r1.strut_length_mm - r2.strut_length_mm
            d_wheel = 2 * delta
            return abs(d_strut / d_wheel)
        except:
            return 0.7

    def sweep_wheel_travel(self, travel_range_mm=(-80, 80),
                           steps=81) -> list[MacPhersonKCResult]:
        """전체 휠 트래블 범위 스윕"""
        travels = np.linspace(travel_range_mm[0], travel_range_mm[1], steps)
        results = []

        # 0에서 시작해서 양방향으로 확장 (수렴 안정성)
        zero_idx = np.argmin(np.abs(travels))
        order = sorted(range(len(travels)), key=lambda i: abs(i - zero_idx))

        for idx in order:
            r = self.solve_position(travels[idx])
            results.append(r)

        # 트래블 순서로 정렬
        results.sort(key=lambda r: r.wheel_travel_mm)
        return results
