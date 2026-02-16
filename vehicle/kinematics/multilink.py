"""
멀티링크 (4-암) 후륜 서스펜션 키네마틱 해석

구성:
- Trailing Arm: front_inner → outer (1 피봇, Y축 회전)
- Upper Arm: inner → outer
- Lower Front Arm: inner → outer
- Lower Rear Arm: inner → outer
- 별도 스프링/댐퍼 (로워암에 마운트)

너클은 4개 암의 outer 포인트로 완전 구속 (과구속 → 부시가 흡수)
해석 시 trailing_arm_outer, upper_arm_outer, lower_front_arm_outer,
lower_rear_arm_outer, wheel_center를 미지수로 설정
"""

import numpy as np
from scipy.optimize import fsolve
from dataclasses import dataclass
from typing import Optional
import yaml


@dataclass
class MultiLinkKCResult:
    """단일 휠 트래블에서의 K&C 결과"""
    wheel_travel_mm: float
    camber_deg: float
    toe_deg: float
    track_change_mm: float
    wheel_center: np.ndarray
    spring_length_mm: float
    damper_length_mm: float
    motion_ratio: float
    roll_center_height_mm: Optional[float]
    instant_center_yz: Optional[np.ndarray]
    anti_squat_pct: Optional[float]
    trailing_arm_outer: np.ndarray
    upper_arm_outer: np.ndarray
    lower_front_arm_outer: np.ndarray
    lower_rear_arm_outer: np.ndarray
    error: Optional[str] = None


class MultiLinkKinematics:
    """멀티링크 4-암 후륜 서스펜션 키네마틱 해석"""

    def __init__(self, hardpoints: dict):
        self.hp = {k: np.array(v, dtype=float) for k, v in hardpoints.items()}
        self._compute_static_lengths()

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'MultiLinkKinematics':
        with open(yaml_path, 'r') as f:
            cfg = yaml.safe_load(f)
        return cls(cfg['hardpoints'])

    def _compute_static_lengths(self):
        hp = self.hp

        # ── 각 암의 링크 길이 ──
        self.L_trailing = np.linalg.norm(
            hp['trailing_arm_outer'] - hp['trailing_arm_front_inner']
        )
        self.L_upper = np.linalg.norm(
            hp['upper_arm_outer'] - hp['upper_arm_inner']
        )
        self.L_lower_front = np.linalg.norm(
            hp['lower_front_arm_outer'] - hp['lower_front_arm_inner']
        )
        self.L_lower_rear = np.linalg.norm(
            hp['lower_rear_arm_outer'] - hp['lower_rear_arm_inner']
        )

        # ── 너클 강체 거리 (outer 포인트 간) ──
        self.L_trail_upper = np.linalg.norm(
            hp['upper_arm_outer'] - hp['trailing_arm_outer']
        )
        self.L_trail_lf = np.linalg.norm(
            hp['lower_front_arm_outer'] - hp['trailing_arm_outer']
        )
        self.L_trail_lr = np.linalg.norm(
            hp['lower_rear_arm_outer'] - hp['trailing_arm_outer']
        )
        self.L_upper_lf = np.linalg.norm(
            hp['lower_front_arm_outer'] - hp['upper_arm_outer']
        )
        self.L_upper_lr = np.linalg.norm(
            hp['lower_rear_arm_outer'] - hp['upper_arm_outer']
        )
        self.L_lf_lr = np.linalg.norm(
            hp['lower_rear_arm_outer'] - hp['lower_front_arm_outer']
        )

        # ── 너클 → 휠센터 거리 ──
        self.L_trail_wc = np.linalg.norm(hp['wheel_center'] - hp['trailing_arm_outer'])
        self.L_upper_wc = np.linalg.norm(hp['wheel_center'] - hp['upper_arm_outer'])
        self.L_lf_wc = np.linalg.norm(hp['wheel_center'] - hp['lower_front_arm_outer'])
        self.L_lr_wc = np.linalg.norm(hp['wheel_center'] - hp['lower_rear_arm_outer'])

        # ── 트레일링암 axis (Y축 회전 가정) ──
        self.trailing_axis = np.array([0, 1, 0], dtype=float)  # Y축 피봇
        ta_vec = hp['trailing_arm_outer'] - hp['trailing_arm_front_inner']
        self.trailing_proj = np.dot(ta_vec, self.trailing_axis)

        # ── 스프링/댐퍼 정적 길이 ──
        self.spring_length_static = np.linalg.norm(
            hp['spring_upper'] - hp['spring_lower']
        )
        self.damper_length_static = np.linalg.norm(
            hp['damper_upper'] - hp['damper_lower']
        )

        # 타이어 반경
        self.tire_radius = np.linalg.norm(hp['wheel_center'] - hp['contact_patch'])

    def solve_position(self, wheel_travel_mm: float) -> MultiLinkKCResult:
        """
        주어진 휠 트래블에서의 위치 해석

        미지수 (12개):
        - trailing_arm_outer [3]
        - upper_arm_outer [3]
        - lower_front_arm_outer [3]
        - lower_rear_arm_outer [3]

        제약조건 (12개):
        1) trailing arm 길이
        2) trailing arm Y축 회전 제약
        3) upper arm 길이
        4) lower front arm 길이
        5) lower rear arm 길이
        6-8) 너클 강체: trail-upper, trail-lf, upper-lf 거리
        9-10) 너클 강체: trail-lr, upper-lr 거리
        11) 너클 강체: lf-lr 거리
        12) 휠 트래블 제약
        """
        hp = self.hp

        # 초기 추정: 외부 제공 또는 Z 방향 이동
        if hasattr(self, '_last_solution') and self._last_solution is not None:
            # 이전 해 기반 보간
            x0 = self._last_solution.copy()
            delta = wheel_travel_mm - self._last_travel
            x0[2] += delta * 0.5
            x0[5] += delta * 0.7
            x0[8] += delta * 0.9
            x0[11] += delta * 0.9
        else:
            dz = wheel_travel_mm
            x0 = np.concatenate([
                hp['trailing_arm_outer'] + [0, 0, dz * 0.5],
                hp['upper_arm_outer'] + [0, 0, dz * 0.7],
                hp['lower_front_arm_outer'] + [0, 0, dz * 0.9],
                hp['lower_rear_arm_outer'] + [0, 0, dz * 0.9],
            ])

        def equations(x):
            ta_o = x[0:3]     # trailing arm outer
            ua_o = x[3:6]     # upper arm outer
            lf_o = x[6:9]     # lower front arm outer
            lr_o = x[9:12]    # lower rear arm outer

            eqs = []

            # 1) Trailing arm 길이
            eqs.append(
                np.linalg.norm(ta_o - hp['trailing_arm_front_inner']) - self.L_trailing
            )

            # 2) Trailing arm Y축 회전: X-Z 평면 운동
            ta_vec = ta_o - hp['trailing_arm_front_inner']
            eqs.append(np.dot(ta_vec, self.trailing_axis) - self.trailing_proj)

            # 3) Upper arm 길이
            eqs.append(
                np.linalg.norm(ua_o - hp['upper_arm_inner']) - self.L_upper
            )

            # 4) Lower front arm 길이
            eqs.append(
                np.linalg.norm(lf_o - hp['lower_front_arm_inner']) - self.L_lower_front
            )

            # 5) Lower rear arm 길이
            eqs.append(
                np.linalg.norm(lr_o - hp['lower_rear_arm_inner']) - self.L_lower_rear
            )

            # 6-11) 너클 강체 조건 (6개 거리)
            eqs.append(np.linalg.norm(ua_o - ta_o) - self.L_trail_upper)
            eqs.append(np.linalg.norm(lf_o - ta_o) - self.L_trail_lf)
            eqs.append(np.linalg.norm(ua_o - lf_o) - self.L_upper_lf)
            eqs.append(np.linalg.norm(lr_o - ta_o) - self.L_trail_lr)
            eqs.append(np.linalg.norm(lr_o - ua_o) - self.L_upper_lr)
            eqs.append(np.linalg.norm(lr_o - lf_o) - self.L_lf_lr)

            # 12) 휠 트래블: wheel_center Z
            wc = self._estimate_wheel_center(ta_o, ua_o, lf_o, lr_o)
            target_cp_z = hp['contact_patch'][2] + wheel_travel_mm
            cp_z = wc[2] - self.tire_radius
            eqs.append(cp_z - target_cp_z)

            return eqs

        try:
            sol, info, ier, msg = fsolve(equations, x0, full_output=True)
            residual = np.max(np.abs(info['fvec']))

            # residual 기반 판단 (ier는 참고만)
            if residual > 1.0:
                # 2차 시도: 이전 성공 위치 기반 초기값
                x0_retry = sol.copy()  # fsolve 최종값에서 재시도
                sol2, info2, ier2, msg2 = fsolve(equations, x0_retry, full_output=True)
                residual2 = np.max(np.abs(info2['fvec']))
                if residual2 < residual:
                    sol, residual = sol2, residual2

            if residual > 1.0:
                return self._error_result(wheel_travel_mm,
                    f"수렴 실패: residual={residual:.4f}")

            ta_o = sol[0:3]
            ua_o = sol[3:6]
            lf_o = sol[6:9]
            lr_o = sol[9:12]

            # 다음 스텝 초기값용 저장
            self._last_solution = sol.copy()
            self._last_travel = wheel_travel_mm

            wc = self._estimate_wheel_center(ta_o, ua_o, lf_o, lr_o)

            return self._compute_outputs(ta_o, ua_o, lf_o, lr_o, wc, wheel_travel_mm)

        except Exception as e:
            return self._error_result(wheel_travel_mm, str(e))

    def _estimate_wheel_center(self, ta_o, ua_o, lf_o, lr_o):
        """4개 outer 포인트에서 wheel_center 추정 (Kabsch)"""
        hp = self.hp

        static_pts = np.array([
            hp['trailing_arm_outer'], hp['upper_arm_outer'],
            hp['lower_front_arm_outer'], hp['lower_rear_arm_outer']
        ])
        current_pts = np.array([ta_o, ua_o, lf_o, lr_o])

        sc = static_pts.mean(axis=0)
        cc = current_pts.mean(axis=0)

        p_s = static_pts - sc
        p_c = current_pts - cc

        H = p_s.T @ p_c
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, d])
        R = Vt.T @ D @ U.T

        wc_rel = hp['wheel_center'] - sc
        wc = R @ wc_rel + cc
        return wc

    def _compute_outputs(self, ta_o, ua_o, lf_o, lr_o, wc, wheel_travel_mm):
        hp = self.hp
        static_wc = hp['wheel_center']

        # ── Camber ──
        # 어퍼암 outer와 로워암 midpoint로 킹핀 대용
        lower_mid = (lf_o + lr_o) / 2.0
        kp_axis = ua_o - lower_mid
        kp_len = np.linalg.norm(kp_axis)
        if kp_len > 0:
            kp_n = kp_axis / kp_len
            camber_rad = np.arctan2(kp_n[1], kp_n[2]) - np.pi / 2
        else:
            camber_rad = 0

        # 정적 대비 변화량
        lower_mid_s = (hp['lower_front_arm_outer'] + hp['lower_rear_arm_outer']) / 2.0
        kp_static = hp['upper_arm_outer'] - lower_mid_s
        kp_static_n = kp_static / np.linalg.norm(kp_static)
        camber_static = np.arctan2(kp_static_n[1], kp_static_n[2]) - np.pi / 2
        camber_deg = np.degrees(camber_rad - camber_static)

        # ── Toe ──
        # 트레일링암 outer의 X 변위 → toe 변화
        ta_dx = ta_o[0] - hp['trailing_arm_outer'][0]
        ta_dy = ta_o[1] - hp['trailing_arm_outer'][1]
        # 간이: trailing arm lever arm 기반
        lever = np.linalg.norm(hp['trailing_arm_outer'][[1]] - hp['trailing_arm_front_inner'][[1]])
        if lever > 0:
            toe_deg = np.degrees(np.arctan2(ta_dx, max(lever, 1.0)))
        else:
            toe_deg = 0

        # ── Track change ──
        track_change = wc[1] - static_wc[1]

        # ── Spring / Damper length ──
        # spring_lower가 lower front arm에 마운트된 것으로 가정
        # spring_lower의 이동을 lower front arm 운동으로 근사
        sl_static = hp['spring_lower']
        sl_delta = lf_o - hp['lower_front_arm_outer']
        sl_current = sl_static + sl_delta * 0.6  # 마운트 위치 보간

        spring_length = np.linalg.norm(hp['spring_upper'] - sl_current)
        damper_length = np.linalg.norm(hp['damper_upper'] - sl_current)

        # ── Motion ratio ──
        spring_comp = self.spring_length_static - spring_length
        if abs(wheel_travel_mm) > 0.01:
            motion_ratio = abs(spring_comp / wheel_travel_mm)
        else:
            motion_ratio = 0.65

        # ── Instant Center (rear view) ──
        ic = self._find_instant_center(ua_o, lf_o, lr_o, hp)
        rc_height = None
        if ic is not None:
            cp_yz = np.array([wc[1], wc[2] - self.tire_radius])
            rc_height = self._roll_center_from_ic(ic, cp_yz)

        # ── Anti-squat (side view) ──
        ic_xz = self._find_side_view_ic(ua_o, lf_o, lr_o, ta_o, hp)
        anti_squat = None
        if ic_xz is not None and ic_xz[1] > 0:
            # Anti-squat % = (IC height / CG height) × 100
            # 간이 계산
            anti_squat = (ic_xz[1] / 530.0) * 100.0  # CG height 530mm 가정

        return MultiLinkKCResult(
            wheel_travel_mm=wheel_travel_mm,
            camber_deg=camber_deg,
            toe_deg=toe_deg,
            track_change_mm=track_change,
            wheel_center=wc,
            spring_length_mm=spring_length,
            damper_length_mm=damper_length,
            motion_ratio=motion_ratio,
            roll_center_height_mm=rc_height,
            instant_center_yz=ic,
            anti_squat_pct=anti_squat,
            trailing_arm_outer=ta_o,
            upper_arm_outer=ua_o,
            lower_front_arm_outer=lf_o,
            lower_rear_arm_outer=lr_o,
        )

    def _find_instant_center(self, ua_o, lf_o, lr_o, hp):
        """Rear view instant center (YZ 평면)"""
        # Upper line: inner → outer
        p1 = hp['upper_arm_inner'][[1, 2]]
        p2 = ua_o[[1, 2]]

        # Lower line: lower arms midpoint inner → outer
        li_mid = (hp['lower_front_arm_inner'] + hp['lower_rear_arm_inner']) / 2.0
        lo_mid = (lf_o + lr_o) / 2.0
        p3 = li_mid[[1, 2]]
        p4 = lo_mid[[1, 2]]

        return self._line_intersect_2d(p1, p2, p3, p4)

    def _find_side_view_ic(self, ua_o, lf_o, lr_o, ta_o, hp):
        """Side view instant center (XZ 평면)"""
        # Upper line
        p1 = hp['upper_arm_inner'][[0, 2]]
        p2 = ua_o[[0, 2]]

        # Lower line
        li_mid = (hp['lower_front_arm_inner'] + hp['lower_rear_arm_inner']) / 2.0
        lo_mid = (lf_o + lr_o) / 2.0
        p3 = li_mid[[0, 2]]
        p4 = lo_mid[[0, 2]]

        return self._line_intersect_2d(p1, p2, p3, p4)

    def _line_intersect_2d(self, p1, p2, p3, p4):
        d1 = p2 - p1
        d2 = p4 - p3
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
        return p1 + t * d1

    def _roll_center_from_ic(self, ic_yz, cp_yz):
        d = cp_yz - ic_yz
        if abs(d[0]) < 1e-10:
            return ic_yz[1]
        t = -ic_yz[0] / d[0]
        return ic_yz[1] + t * d[1]

    def _error_result(self, wheel_travel_mm, error_msg):
        hp = self.hp
        return MultiLinkKCResult(
            wheel_travel_mm=wheel_travel_mm,
            camber_deg=0, toe_deg=0, track_change_mm=0,
            wheel_center=hp['wheel_center'],
            spring_length_mm=self.spring_length_static,
            damper_length_mm=self.damper_length_static,
            motion_ratio=0, roll_center_height_mm=None,
            instant_center_yz=None, anti_squat_pct=None,
            trailing_arm_outer=hp['trailing_arm_outer'],
            upper_arm_outer=hp['upper_arm_outer'],
            lower_front_arm_outer=hp['lower_front_arm_outer'],
            lower_rear_arm_outer=hp['lower_rear_arm_outer'],
            error=error_msg,
        )

    def sweep_wheel_travel(self, travel_range_mm=(-80, 80),
                           steps=81) -> list:
        """전체 휠 트래블 스윕"""
        travels = np.linspace(travel_range_mm[0], travel_range_mm[1], steps)
        results = []

        # 초기값 체인 리셋
        self._last_solution = None
        self._last_travel = 0.0

        zero_idx = np.argmin(np.abs(travels))
        order = sorted(range(len(travels)), key=lambda i: abs(i - zero_idx))

        for idx in order:
            r = self.solve_position(travels[idx])
            results.append(r)

        results.sort(key=lambda r: r.wheel_travel_mm)
        return results
