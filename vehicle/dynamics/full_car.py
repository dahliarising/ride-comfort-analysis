"""
Full Car Ride 동역학 모델 (7-DOF) — Optimized

상태변수:
- z_s: 스프렁 매스 바운스 [mm]
- theta: 피치 [rad]
- phi: 롤 [rad]
- z_u1~z_u4: 4개 휠 언스프렁 매스 바운스 [mm]

인덱스: 1=FL, 2=FR, 3=RL, 4=RR

입력: 4개 휠 위치의 노면 프로파일 z_r1~z_r4
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FullCarParams:
    """Full Car 모델 파라미터"""
    # 질량/관성
    m_s: float = 1400.0        # 스프렁 매스 [kg]
    I_xx: float = 600.0        # 롤 관성 [kg·m²]
    I_yy: float = 2500.0       # 피치 관성 [kg·m²]
    m_u: np.ndarray = field(default_factory=lambda: np.array([42, 42, 45, 45], dtype=float))

    # 기하학
    a: float = 1.15            # CG ~ 전축 [m]
    b: float = 1.55            # CG ~ 후축 [m]
    tf: float = 0.76           # 전축 반트랙 [m]
    tr: float = 0.765          # 후축 반트랙 [m]

    # 등가 휠 레이트 [N/m] (하드포인트/부시 반영 후)
    k_s: np.ndarray = field(default_factory=lambda: np.array(
        [22000, 22000, 25000, 25000], dtype=float))

    # 등가 감쇠 [N·s/m] — 간이: 압축/리바운드 평균
    c_s: np.ndarray = field(default_factory=lambda: np.array(
        [1800, 1800, 2200, 2200], dtype=float))

    # 타이어 강성 [N/m]
    k_t: np.ndarray = field(default_factory=lambda: np.array(
        [220000, 220000, 220000, 220000], dtype=float))

    # 타이어 감쇠 [N·s/m] (작음)
    c_t: np.ndarray = field(default_factory=lambda: np.array(
        [200, 200, 200, 200], dtype=float))

    # ARB 롤 강성 [N·m/rad]
    k_arb_f: float = 0.0
    k_arb_r: float = 0.0

    # 댐퍼 비선형 F-V 곡선 (m/s, N)
    damper_comp_f: Optional[np.ndarray] = None  # shape (N,2)
    damper_reb_f: Optional[np.ndarray] = None
    damper_comp_r: Optional[np.ndarray] = None
    damper_reb_r: Optional[np.ndarray] = None

    def lever_arms(self):
        """각 휠의 레버 암 [a/b, tf/tr]"""
        return {
            'pitch': np.array([self.a, self.a, -self.b, -self.b]),
            'roll': np.array([-self.tf, self.tf, -self.tr, self.tr]),
        }


@dataclass
class SimulationResult:
    """시뮬레이션 결과"""
    time_s: np.ndarray
    z_s: np.ndarray          # 스프렁 매스 바운스 [m]
    theta: np.ndarray        # 피치 [rad]
    phi: np.ndarray          # 롤 [rad]
    z_u: np.ndarray          # 4 × N 언스프렁 매스 [m]
    zd_s: np.ndarray         # 바운스 속도 [m/s]
    thetad: np.ndarray       # 피치 속도 [rad/s]
    phid: np.ndarray         # 롤 속도 [rad/s]
    zd_u: np.ndarray         # 4 × N 언스프렁 속도 [m/s]

    # 가속도 (후처리)
    accel_cg_z: np.ndarray = None     # CG 수직 가속도 [m/s²]
    accel_seat_z: np.ndarray = None   # 시트 위치 가속도 [m/s²]
    accel_floor_z: np.ndarray = None  # 플로어 가속도 [m/s²]
    susp_deflection: np.ndarray = None  # 4 × N 서스펜션 변위 [m]
    tire_deflection: np.ndarray = None  # 4 × N 타이어 변위 [m]


def _interp_road(t, time_arr, road_4xN):
    """Fast vectorized road interpolation for all 4 wheels."""
    idx = np.searchsorted(time_arr, t, side='right') - 1
    idx = max(0, min(idx, len(time_arr) - 2))
    t0 = time_arr[idx]
    t1 = time_arr[idx + 1]
    dt_seg = t1 - t0
    if dt_seg > 0:
        alpha = (t - t0) / dt_seg
    else:
        alpha = 0.0
    return road_4xN[:, idx] * (1.0 - alpha) + road_4xN[:, idx + 1] * alpha


class FullCarRideModel:
    """7-DOF Full Car 승차감 모델"""

    def __init__(self, params: FullCarParams):
        self.p = params
        self.levers = params.lever_arms()

    def simulate(self, road_inputs: np.ndarray,
                 time: np.ndarray,
                 method: str = 'RK45') -> SimulationResult:
        """
        시뮬레이션 실행

        road_inputs: (4, N) 배열, 각 휠 위치의 노면 높이 [m]
        time: (N,) 시간 배열 [s]
        """
        p = self.p
        lp = self.levers['pitch']
        lr = self.levers['roll']

        # Pre-compute constants for fast access in derivatives
        k_s = p.k_s
        c_s = p.c_s
        k_t = p.k_t
        c_t = p.c_t
        m_s = p.m_s
        I_xx = p.I_xx
        I_yy = p.I_yy
        m_u = p.m_u
        k_arb_f = p.k_arb_f
        k_arb_r = p.k_arb_r
        tf_half = p.tf
        tr_half = p.tr
        inv_2tf = 1.0 / (2.0 * tf_half) if tf_half > 0 else 0.0
        inv_2tr = 1.0 / (2.0 * tr_half) if tr_half > 0 else 0.0

        # Check if nonlinear damper curves are available
        has_nl_f = p.damper_comp_f is not None and p.damper_reb_f is not None
        has_nl_r = p.damper_comp_r is not None and p.damper_reb_r is not None

        # Pre-extract F-V curve arrays for direct use
        if has_nl_f:
            comp_f_v = p.damper_comp_f[:, 0]
            comp_f_f = p.damper_comp_f[:, 1]
            reb_f_v = p.damper_reb_f[:, 0]
            reb_f_f = p.damper_reb_f[:, 1]
        if has_nl_r:
            comp_r_v = p.damper_comp_r[:, 0]
            comp_r_f = p.damper_comp_r[:, 1]
            reb_r_v = p.damper_reb_r[:, 0]
            reb_r_f = p.damper_reb_r[:, 1]

        # Ensure road data is contiguous C-array for fast access
        road_4 = np.ascontiguousarray(road_inputs, dtype=np.float64)
        time_arr = np.ascontiguousarray(time, dtype=np.float64)

        # Pre-allocate output array to avoid concatenation in hot path
        _out = np.empty(14)

        def derivatives(t, state):
            """상태 미분 방정식 (vectorized)"""
            z_s = state[0]
            theta = state[1]
            phi = state[2]
            z_u = state[3:7]
            zd_s = state[7]
            thetad = state[8]
            phid = state[9]
            zd_u = state[10:14]

            # 노면 입력 (fast linear interp)
            z_r = _interp_road(t, time_arr, road_4)

            # 각 코너의 스프렁 매스 변위 (vectorized)
            z_s_corner = z_s + lp * theta + lr * phi
            zd_s_corner = zd_s + lp * thetad + lr * phid

            # 서스펜션 변위/속도
            dz = z_s_corner - z_u
            dv = zd_s_corner - zd_u

            # 스프링 힘 (vectorized)
            f_spring = -k_s * dz

            # 댐퍼 힘
            f_damp = np.empty(4)
            if has_nl_f:
                for i in range(2):
                    vi = dv[i]
                    if vi >= 0:
                        f_damp[i] = -np.interp(vi, comp_f_v, comp_f_f)
                    else:
                        f_damp[i] = np.interp(-vi, reb_f_v, reb_f_f)
            else:
                f_damp[0] = -c_s[0] * dv[0]
                f_damp[1] = -c_s[1] * dv[1]

            if has_nl_r:
                for i in range(2, 4):
                    vi = dv[i]
                    if vi >= 0:
                        f_damp[i] = -np.interp(vi, comp_r_v, comp_r_f)
                    else:
                        f_damp[i] = np.interp(-vi, reb_r_v, reb_r_f)
            else:
                f_damp[2] = -c_s[2] * dv[2]
                f_damp[3] = -c_s[3] * dv[3]

            f_susp = f_spring + f_damp

            # 타이어 힘 (vectorized)
            f_tire = -k_t * (z_u - z_r) - c_t * zd_u

            # ARB 모멘트
            M_arb_f = k_arb_f * (z_u[1] - z_u[0]) * inv_2tf
            M_arb_r = k_arb_r * (z_u[3] - z_u[2]) * inv_2tr

            # 스프렁 매스 운동방정식
            F_z = f_susp[0] + f_susp[1] + f_susp[2] + f_susp[3]
            M_theta = f_susp[0]*lp[0] + f_susp[1]*lp[1] + f_susp[2]*lp[2] + f_susp[3]*lp[3]
            M_phi = f_susp[0]*lr[0] + f_susp[1]*lr[1] + f_susp[2]*lr[2] + f_susp[3]*lr[3] - M_arb_f - M_arb_r

            # 출력
            _out[0] = zd_s
            _out[1] = thetad
            _out[2] = phid
            _out[3] = zd_u[0]; _out[4] = zd_u[1]; _out[5] = zd_u[2]; _out[6] = zd_u[3]
            _out[7] = F_z / m_s
            _out[8] = M_theta / I_yy
            _out[9] = M_phi / I_xx
            _out[10] = (-f_susp[0] + f_tire[0]) / m_u[0]
            _out[11] = (-f_susp[1] + f_tire[1]) / m_u[1]
            _out[12] = (-f_susp[2] + f_tire[2]) / m_u[2]
            _out[13] = (-f_susp[3] + f_tire[3]) / m_u[3]
            return _out.copy()

        # 초기 조건 (정지 상태)
        x0 = np.zeros(14)

        # 적분 — relaxed tolerances for ride comfort (sufficient accuracy)
        sol = solve_ivp(
            derivatives,
            t_span=(time[0], time[-1]),
            y0=x0,
            method=method,
            t_eval=time,
            max_step=0.005,
            rtol=1e-4,
            atol=1e-7,
        )

        if not sol.success:
            print(f"Warning: solver message: {sol.message}")

        y = sol.y
        t_out = sol.t

        result = SimulationResult(
            time_s=t_out,
            z_s=y[0],
            theta=y[1],
            phi=y[2],
            z_u=y[3:7],
            zd_s=y[7],
            thetad=y[8],
            phid=y[9],
            zd_u=y[10:14],
        )

        # 후처리: 가속도 계산
        self._compute_accelerations(result, road_inputs, time)

        return result

    @staticmethod
    def _damper_force(dv, comp_curve, reb_curve, c_linear):
        """Return damping force opposing relative velocity dv."""
        if dv == 0:
            return 0.0
        v = abs(dv)
        if dv >= 0 and comp_curve is not None and len(comp_curve) > 0:
            f_mag = np.interp(v, comp_curve[:, 0], comp_curve[:, 1])
            return -f_mag
        if dv < 0 and reb_curve is not None and len(reb_curve) > 0:
            f_mag = np.interp(v, reb_curve[:, 0], reb_curve[:, 1])
            return f_mag
        return -c_linear * dv

    def _compute_accelerations(self, result: SimulationResult,
                                road_inputs: np.ndarray,
                                time: np.ndarray):
        """가속도 및 파생 결과 계산"""
        p = self.p
        lp = self.levers['pitch']
        lr = self.levers['roll']
        N = len(result.time_s)

        # CG 수직 가속도 (수치 미분)
        result.accel_cg_z = np.gradient(result.zd_s, result.time_s)

        # 시트 위치 가속도 (CG 앞쪽 0.3m 가정)
        seat_x = 0.3
        zd_seat = result.zd_s + seat_x * result.thetad
        result.accel_seat_z = np.gradient(zd_seat, result.time_s)

        # 플로어 가속도
        zd_floor = result.zd_s + seat_x * result.thetad
        result.accel_floor_z = np.gradient(zd_floor, result.time_s)

        # 서스펜션 변위 (fully vectorized: 4×N in one shot)
        lp_v = lp.reshape(4, 1)
        lr_v = lr.reshape(4, 1)
        z_s_corners = result.z_s + lp_v * result.theta + lr_v * result.phi
        result.susp_deflection = z_s_corners - result.z_u

        # 타이어 변위 (vectorized interp: build road matrix once)
        if np.array_equal(result.time_s, time):
            road_at_t = road_inputs
        else:
            road_at_t = np.vstack([
                np.interp(result.time_s, time, road_inputs[i]) for i in range(4)
            ])
        result.tire_deflection = result.z_u - road_at_t

    @classmethod
    def from_config(cls, vehicle_yaml: str,
                    front_effective_rates: dict,
                    rear_effective_rates: dict,
                    k_arb_f: float = 0.0,
                    k_arb_r: float = 0.0,
                    total_mass_kg: float = None,
                    m_u_f: float = None,
                    m_u_r: float = None,
                    damper_comp_f=None,
                    damper_reb_f=None,
                    damper_comp_r=None,
                    damper_reb_r=None) -> 'FullCarRideModel':
        """
        YAML + K&C 해석 결과로 모델 생성

        front/rear_effective_rates: ComplianceAnalyzer.get_effective_rates() 결과
        """
        import yaml
        with open(vehicle_yaml, 'r') as f:
            cfg = yaml.safe_load(f)

        v = cfg['vehicle']
        a = v['cg_to_front_axle_mm'] / 1000.0
        b = v['cg_to_rear_axle_mm'] / 1000.0

        # 등가 레이트 적용 (N/mm → N/m)
        k_f = front_effective_rates['effective_wheel_rate_with_bush_N_per_mm'] * 1000.0
        k_r = rear_effective_rates['effective_wheel_rate_with_bush_N_per_mm'] * 1000.0

        c_f = (front_effective_rates['effective_damping_comp_Ns_per_mm'] +
               front_effective_rates['effective_damping_reb_Ns_per_mm']) / 2.0 * 1000.0
        c_r = (rear_effective_rates['effective_damping_comp_Ns_per_mm'] +
               rear_effective_rates['effective_damping_reb_Ns_per_mm']) / 2.0 * 1000.0

        m_u_f = float(m_u_f if m_u_f is not None else v.get('front_unsprung_mass_per_wheel_kg', 42))
        m_u_r = float(m_u_r if m_u_r is not None else v.get('rear_unsprung_mass_per_wheel_kg', 45))
        m_u = np.array([m_u_f, m_u_f, m_u_r, m_u_r], dtype=float)

        k_t_f = float(v.get('front_tire_stiffness_N_per_mm', 200.0)) * 1000.0
        k_t_r = float(v.get('rear_tire_stiffness_N_per_mm', 200.0)) * 1000.0
        total_mass_kg = float(total_mass_kg if total_mass_kg is not None else v['total_mass_kg'])

        def _curve_to_np(curve):
            if curve is None:
                return None
            arr = np.array(curve, dtype=float)
            if arr.size == 0:
                return None
            arr = arr[arr[:, 0].argsort()]
            return arr

        params = FullCarParams(
            m_s=total_mass_kg - np.sum(m_u),
            I_xx=v['Ixx_roll_kg_m2'],
            I_yy=v['Iyy_pitch_kg_m2'],
            m_u=m_u,
            a=a, b=b,
            tf=v['front_track_mm'] / 2000.0,
            tr=v['rear_track_mm'] / 2000.0,
            k_s=np.array([k_f, k_f, k_r, k_r]),
            c_s=np.array([c_f, c_f, c_r, c_r]),
            k_t=np.array([k_t_f, k_t_f, k_t_r, k_t_r], dtype=float),
            k_arb_f=float(k_arb_f),
            k_arb_r=float(k_arb_r),
            damper_comp_f=_curve_to_np(damper_comp_f),
            damper_reb_f=_curve_to_np(damper_reb_f),
            damper_comp_r=_curve_to_np(damper_comp_r),
            damper_reb_r=_curve_to_np(damper_reb_r),
        )

        return cls(params)
