"""
ML 기반 부품 파라미터 최적화
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Pipeline:
  1. Latin Hypercube Sampling (선택 파라미터 공간 균일 탐색)
  2. 각 샘플 → 간략화 파이프라인 평가 (~0.5-1s/sample)
  3. Gaussian Process Surrogate 피팅 (sklearn Matérn 2.5)
  4. Differential Evolution으로 3-타겟 최적화 (Comfort / Balanced / Sporty)
  5. OptimizationResult 반환
"""

import os
import sys
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ══════════════════════════════════════════════════════════════════
# 조정 가능 부품 정의
# ══════════════════════════════════════════════════════════════════
TUNABLE_COMPONENTS: dict[str, dict] = {
    # Springs
    "f_spring": {
        "label": "Front Spring Rate", "unit": "N/mm",
        "range": [16.0, 55.0], "group": "Springs",
        "desc": "전륜 스프링 레이트 — 낮을수록 승차감↑, 높을수록 핸들링↑",
    },
    "r_spring": {
        "label": "Rear Spring Rate", "unit": "N/mm",
        "range": [20.0, 60.0], "group": "Springs",
        "desc": "후륜 스프링 레이트",
    },
    # Dampers
    "f_damp_comp": {
        "label": "Front Damper Compression", "unit": "Ns/mm",
        "range": [0.4, 5.0], "group": "Dampers",
        "desc": "전륜 댐퍼 압축 감쇠력",
    },
    "f_damp_reb": {
        "label": "Front Damper Rebound", "unit": "Ns/mm",
        "range": [1.0, 10.0], "group": "Dampers",
        "desc": "전륜 댐퍼 리바운드 감쇠력 (보통 압축의 2-3배)",
    },
    "r_damp_comp": {
        "label": "Rear Damper Compression", "unit": "Ns/mm",
        "range": [0.4, 5.0], "group": "Dampers",
        "desc": "후륜 댐퍼 압축 감쇠력",
    },
    "r_damp_reb": {
        "label": "Rear Damper Rebound", "unit": "Ns/mm",
        "range": [1.0, 10.0], "group": "Dampers",
        "desc": "후륜 댐퍼 리바운드 감쇠력",
    },
    # Bushings
    "f_bush_lca_f": {
        "label": "Front Bush — LCA Front Radial", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "전륜 LCA 전방 부시 래디얼 강성 — 낮을수록 컴플라이언스 흡수",
    },
    "f_bush_lca_r": {
        "label": "Front Bush — LCA Rear Radial", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "전륜 LCA 후방 부시 래디얼 강성",
    },
    "f_bush_strut": {
        "label": "Front Bush — Strut Upper", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "전륜 스트럿 상단 마운트 부시 (소음/승차감에 직결)",
    },
    "r_bush_trail": {
        "label": "Rear Bush — Trailing Arm", "unit": "N/mm",
        "range": [100.0, 3500.0], "group": "Bushings",
        "desc": "후륜 트레일링암 부시 — 종방향 컴플라이언스에 가장 큰 영향",
    },
    "r_bush_upper": {
        "label": "Rear Bush — Upper Arm", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "후륜 어퍼암 부시",
    },
    "r_bush_low_f": {
        "label": "Rear Bush — Lower Arm Front", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "후륜 로워암 전방 부시",
    },
    "r_bush_low_r": {
        "label": "Rear Bush — Lower Arm Rear", "unit": "N/mm",
        "range": [60.0, 3000.0], "group": "Bushings",
        "desc": "후륜 로워암 후방 부시",
    },
    # ARB
    "f_arb": {
        "label": "Front ARB Rate", "unit": "N/mm",
        "range": [0.0, 350.0], "group": "ARB",
        "desc": "전륜 스태빌라이저바 등가 강성 — 롤 강성↑, 독립 바운스 댐핑 없음",
    },
    "r_arb": {
        "label": "Rear ARB Rate", "unit": "N/mm",
        "range": [0.0, 350.0], "group": "ARB",
        "desc": "후륜 스태빌라이저바 등가 강성",
    },
}

GROUPS = ["Springs", "Dampers", "Bushings", "ARB"]


# ══════════════════════════════════════════════════════════════════
# 결과 데이터클래스
# ══════════════════════════════════════════════════════════════════
@dataclass
class OptimizationResult:
    target: str                        # 'comfort' | 'balanced' | 'sporty'
    params: dict                       # {key: optimal_value}
    score: float                       # 0-10
    rms: float                         # Wk RMS [m/s²]
    vdv: float                         # Vibration Dose Value
    crest: float                       # Crest factor
    nat_freq_f: float                  # Front natural freq [Hz]
    nat_freq_r: float                  # Rear natural freq [Hz]
    zeta_f: float = 0.0               # Front damping ratio
    zeta_r: float = 0.0               # Rear damping ratio
    delta: dict = field(default_factory=dict)   # param delta from base
    surrogate_std: float = 0.0        # GP uncertainty (lower = more confident)
    n_samples_used: int = 0


# ══════════════════════════════════════════════════════════════════
# 메인 옵티마이저
# ══════════════════════════════════════════════════════════════════
class ComponentOptimizer:
    """
    GP 서러게이트 기반 부품 최적화기.

    사용법:
        opt = ComponentOptimizer(base_params, road_class='B', velocity_kmh=80)
        results = opt.optimize(['f_spring', 'r_spring', 'f_damp_comp'], n_samples=50)
        # results: {'comfort': OptimizationResult, 'balanced': ..., 'sporty': ...}
    """

    def __init__(self, base_params: dict, road_class: str = 'B',
                 velocity_kmh: float = 80.0, config_dir: str = 'config'):
        self.base = base_params      # {key: current_value}
        self.road_class = road_class
        self.velocity_kmh = velocity_kmh
        self.config_dir = config_dir

    def optimize(
        self,
        selected_keys: list[str],
        n_samples: int = 50,
        callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> dict[str, OptimizationResult]:
        """
        Parameters
        ----------
        selected_keys : 최적화할 파라미터 키 목록 (TUNABLE_COMPONENTS의 키)
        n_samples     : LHS 샘플 수 (많을수록 정확, 더 오래 걸림)
        callback      : callback(done, total, message) — 진행 상황 보고

        Returns
        -------
        {'comfort': ..., 'balanced': ..., 'sporty': ...}
        """
        from scipy.stats.qmc import LatinHypercube
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
        from sklearn.preprocessing import MinMaxScaler
        from scipy.optimize import differential_evolution

        bounds = [TUNABLE_COMPONENTS[k]['range'] for k in selected_keys]

        # ── 1. Latin Hypercube Sampling ─────────────────────────────
        sampler = LatinHypercube(d=len(selected_keys), seed=42)
        lhs_unit = sampler.random(n_samples)
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        X = lo + lhs_unit * (hi - lo)

        # ── 2. Evaluate samples ─────────────────────────────────────
        Y_score = np.zeros(n_samples)
        Y_rms   = np.zeros(n_samples)
        Y_vdv   = np.zeros(n_samples)
        Y_crest = np.zeros(n_samples)

        for i, xi in enumerate(X):
            override = {k: float(xi[j]) for j, k in enumerate(selected_keys)}
            params = {**self.base, **override}
            try:
                ev = _fast_evaluate(params, self.road_class,
                                    self.velocity_kmh, self.config_dir)
                Y_score[i] = ev['score']
                Y_rms[i]   = ev['rms']
                Y_vdv[i]   = ev['vdv']
                Y_crest[i] = ev['crest']
            except Exception as e:
                Y_score[i] = 5.0
                Y_rms[i]   = 0.5
                Y_vdv[i]   = 0.5
                Y_crest[i] = 3.0
            if callback:
                callback(i + 1, n_samples, f"Sample {i+1}/{n_samples} evaluated")

        # ── 3. GP Surrogate ─────────────────────────────────────────
        scaler = MinMaxScaler().fit(X)
        Xs = scaler.transform(X)

        kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(
            length_scale=np.ones(len(selected_keys)),
            length_scale_bounds=(0.05, 5.0), nu=2.5
        ) + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-5, 0.5))

        gp_score = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=8, normalize_y=True
        ).fit(Xs, Y_score)
        gp_rms = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=5, normalize_y=True
        ).fit(Xs, Y_rms)

        if callback:
            callback(n_samples, n_samples, "GP surrogate fitted — optimizing...")

        # ── 4. Optimize for 3 targets ──────────────────────────────
        def _obj_comfort(x):
            """Minimize Wk RMS — 순수 승차감 최적"""
            xs = scaler.transform(x.reshape(1, -1))
            return float(gp_rms.predict(xs)[0])

        def _obj_balanced(x):
            """Maximize overall score — 균형 최적"""
            xs = scaler.transform(x.reshape(1, -1))
            return -float(gp_score.predict(xs)[0])

        def _obj_sporty(x):
            """Score 유지 + 높은 스프링/댐퍼 — 스포츠 지향"""
            xs = scaler.transform(x.reshape(1, -1))
            score_m = float(gp_score.predict(xs)[0])
            # 스프링/댐퍼가 높은 쪽 선호 (정규화 상한 bias)
            sporty_pen = 0.0
            for j, k in enumerate(selected_keys):
                if k in ('f_spring', 'r_spring', 'f_damp_comp', 'f_damp_reb',
                         'r_damp_comp', 'r_damp_reb', 'f_arb', 'r_arb'):
                    lo_j, hi_j = bounds[j]
                    normalized = (x[j] - lo_j) / max(hi_j - lo_j, 1e-6)
                    sporty_pen -= 0.3 * normalized   # 상한 방향 보너스
                elif k.startswith(('f_bush', 'r_bush')):
                    lo_j, hi_j = bounds[j]
                    normalized = (x[j] - lo_j) / max(hi_j - lo_j, 1e-6)
                    sporty_pen += 0.1 * normalized   # 부시는 중간값 선호
            return -(score_m * 0.7) + sporty_pen

        de_kw = dict(bounds=bounds, seed=42, maxiter=200, tol=0.005,
                     popsize=15, polish=True, workers=1)

        res_c = differential_evolution(_obj_comfort,  **de_kw)
        res_b = differential_evolution(_obj_balanced, **de_kw)
        res_s = differential_evolution(_obj_sporty,   **de_kw)

        # ── 5. Verify optimal points with real evaluation ───────────
        def _make_result(opt_x, target):
            opt_params = {k: float(opt_x[j]) for j, k in enumerate(selected_keys)}
            full_params = {**self.base, **opt_params}
            try:
                ev = _fast_evaluate(full_params, self.road_class,
                                    self.velocity_kmh, self.config_dir)
            except Exception:
                ev = {'score': 5.0, 'rms': 0.5, 'vdv': 0.5, 'crest': 3.0,
                      'nat_freq_f': 1.2, 'nat_freq_r': 1.4,
                      'zeta_f': 0.3, 'zeta_r': 0.3}

            xs = scaler.transform(opt_x.reshape(1, -1))
            _, std = gp_score.predict(xs, return_std=True)

            delta = {}
            for k, v in opt_params.items():
                base_v = self.base.get(k, v)
                delta[k] = round(v - base_v, 4)

            return OptimizationResult(
                target=target,
                params=opt_params,
                score=ev['score'],
                rms=ev['rms'],
                vdv=ev['vdv'],
                crest=ev['crest'],
                nat_freq_f=ev.get('nat_freq_f', 0.0),
                nat_freq_r=ev.get('nat_freq_r', 0.0),
                zeta_f=ev.get('zeta_f', 0.0),
                zeta_r=ev.get('zeta_r', 0.0),
                delta=delta,
                surrogate_std=float(std[0]),
                n_samples_used=n_samples,
            )

        if callback:
            callback(n_samples, n_samples, "Verifying optimal points...")

        return {
            'comfort':  _make_result(res_c.x, 'comfort'),
            'balanced': _make_result(res_b.x, 'balanced'),
            'sporty':   _make_result(res_s.x, 'sporty'),
        }


# ══════════════════════════════════════════════════════════════════
# 빠른 단일 평가 (모듈 수준 함수 — pickling 가능)
# ══════════════════════════════════════════════════════════════════
def _fast_evaluate(params: dict, road_class: str,
                   velocity_kmh: float, config_dir: str) -> dict:
    """
    간략화 파이프라인으로 단일 파라미터 세트 평가.
    K&C: 정적 위치(0mm)만 계산 → MR 추출 (sweep 생략으로 ~10× 빠름)
    Returns: {score, rms, vdv, crest, nat_freq_f, nat_freq_r, zeta_f, zeta_r}
    """
    import yaml
    from vehicle.kinematics.macpherson import MacPhersonKinematics
    from vehicle.kinematics.multilink import MultiLinkKinematics
    from vehicle.dynamics.full_car import FullCarRideModel, FullCarParams
    from road.road_profile import generate_iso8608_road_fft
    from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer

    # ── Config 로드 ───────────────────────────────────────────────
    v_path = os.path.join(config_dir, 'vehicle.yaml')
    f_path = os.path.join(config_dir, 'front_macpherson.yaml')
    r_path = os.path.join(config_dir, 'rear_multilink.yaml')

    with open(v_path) as fh: veh_cfg = yaml.safe_load(fh)
    with open(f_path) as fh: front_cfg = yaml.safe_load(fh)
    with open(r_path) as fh: rear_cfg = yaml.safe_load(fh)

    v = veh_cfg['vehicle']

    # ── Static K&C → motion ratio ─────────────────────────────────
    try:
        f_static = MacPhersonKinematics(front_cfg['hardpoints']).solve_position(0.0)
        f_mr = f_static.motion_ratio if (f_static.error is None
                                          and f_static.motion_ratio > 0.1) else 0.70
    except Exception:
        f_mr = 0.70

    try:
        r_static = MultiLinkKinematics(rear_cfg['hardpoints']).solve_position(0.0)
        r_mr = r_static.motion_ratio if (r_static.error is None
                                          and r_static.motion_ratio > 0.1) else 0.65
    except Exception:
        r_mr = 0.65

    # ── Effective rates (스프링 + 부시 직렬) ─────────────────────
    f_spring = float(params.get('f_spring', 28.0))   # N/mm
    r_spring = float(params.get('r_spring', 32.0))
    f_wheel  = f_spring * f_mr ** 2
    r_wheel  = r_spring * r_mr ** 2

    f_bush_vert = _bush_vertical_stiffness(params, 'front')
    r_bush_vert = _bush_vertical_stiffness(params, 'rear')

    f_eff = 1.0 / (1.0/f_wheel + 1.0/f_bush_vert) if f_bush_vert > 0 else f_wheel
    r_eff = 1.0 / (1.0/r_wheel + 1.0/r_bush_vert) if r_bush_vert > 0 else r_wheel

    f_damp = (float(params.get('f_damp_comp', 1.5))
              + float(params.get('f_damp_reb',  3.0))) / 2.0 * f_mr ** 2
    r_damp = (float(params.get('r_damp_comp', 1.8))
              + float(params.get('r_damp_reb',  3.5))) / 2.0 * r_mr ** 2

    # ── ARB → roll stiffness [N·m/rad] ───────────────────────────
    tf = v['front_track_mm'] / 1000.0
    tr = v['rear_track_mm']  / 1000.0
    k_arb_f = float(params.get('f_arb', 0.0)) * 1000.0 * (tf ** 2)
    k_arb_r = float(params.get('r_arb', 0.0)) * 1000.0 * (tr ** 2)

    # ── Masses ────────────────────────────────────────────────────
    m_u_f = float(v.get('front_unsprung_mass_per_wheel_kg', 42))
    m_u_r = float(v.get('rear_unsprung_mass_per_wheel_kg', 45))
    m_u_sum = 2 * m_u_f + 2 * m_u_r
    m_s = float(v['total_mass_kg']) - m_u_sum

    model_p = FullCarParams(
        m_s=m_s,
        I_xx=float(v['Ixx_roll_kg_m2']),
        I_yy=float(v['Iyy_pitch_kg_m2']),
        m_u=np.array([m_u_f, m_u_f, m_u_r, m_u_r]),
        a=v['cg_to_front_axle_mm'] / 1000.0,
        b=v['cg_to_rear_axle_mm']  / 1000.0,
        tf=tf / 2.0,
        tr=tr / 2.0,
        k_s=np.array([f_eff, f_eff, r_eff, r_eff]) * 1000.0,   # N/mm→N/m
        c_s=np.array([f_damp, f_damp, r_damp, r_damp]) * 1000.0,
        k_arb_f=k_arb_f,
        k_arb_r=k_arb_r,
    )

    ride_model = FullCarRideModel(model_p)

    # ── Road (짧은 시뮬: dt=5ms, 6s) ────────────────────────────
    dt = 0.005
    road = generate_iso8608_road_fft(road_class, velocity_kmh, 6.0, dt)

    wb = (v['cg_to_front_axle_mm'] + v['cg_to_rear_axle_mm']) / 1000.0
    v_ms = velocity_kmh / 3.6
    delay = int(wb / v_ms / dt) if v_ms > 0 else 0

    N = len(road.elevation_m)
    road_4w = np.zeros((4, N))
    road_4w[0] = road.elevation_m
    road_4w[1] = road.elevation_m
    if 0 < delay < N:
        road_4w[2, delay:] = road.elevation_m[:-delay]
        road_4w[3, delay:] = road.elevation_m[:-delay]

    sim = ride_model.simulate(road_4w, road.time_s)

    # ── ISO 2631 ──────────────────────────────────────────────────
    evaluator = ISO2631Evaluator(fs=1.0 / dt)
    iso_result = evaluator.evaluate(sim.accel_cg_z, weighting='Wk')
    score_dict = RideComfortScorer().score(iso_result)

    # ── Natural frequency & damping ratio ─────────────────────────
    # quarter-car approximation per axle: fn = (1/2π)√(k_eff/m_corner)
    m_corner_f = m_s / 2.0 + m_u_f   # approximate front corner mass
    m_corner_r = m_s / 2.0 + m_u_r
    k_f_total  = f_eff * 1000.0 + float(v.get('front_tire_stiffness_N_per_mm', 200.0)) * 1000.0
    k_r_total  = r_eff * 1000.0 + float(v.get('rear_tire_stiffness_N_per_mm',  200.0)) * 1000.0
    # Body mode (sprung only)
    k_eff_f_si = f_eff * 1000.0
    k_eff_r_si = r_eff * 1000.0
    m_s_f = m_s * (v['cg_to_rear_axle_mm'] / (v['cg_to_front_axle_mm'] + v['cg_to_rear_axle_mm']))
    m_s_r = m_s - m_s_f
    nat_f = math.sqrt(k_eff_f_si / max(m_s_f, 1.0)) / (2 * math.pi)
    nat_r = math.sqrt(k_eff_r_si / max(m_s_r, 1.0)) / (2 * math.pi)

    c_eff_f = f_damp * 1000.0
    c_eff_r = r_damp * 1000.0
    c_crit_f = 2.0 * math.sqrt(k_eff_f_si * max(m_s_f, 1.0))
    c_crit_r = 2.0 * math.sqrt(k_eff_r_si * max(m_s_r, 1.0))
    zeta_f = c_eff_f / max(c_crit_f, 1.0)
    zeta_r = c_eff_r / max(c_crit_r, 1.0)

    return {
        'score':     float(score_dict['total_score']),
        'rms':       float(iso_result.rms),
        'vdv':       float(iso_result.vdv),
        'crest':     float(iso_result.crest_factor),
        'nat_freq_f': nat_f,
        'nat_freq_r': nat_r,
        'zeta_f':    zeta_f,
        'zeta_r':    zeta_r,
    }


def _bush_vertical_stiffness(params: dict, axle: str) -> float:
    """
    래디얼 부시 강성 → 수직 등가 강성 추정.
    수직 컴플라이언스는 래디얼의 ~25-35% (장착 방향, 레버암 기하에 따라).
    전/후 멀티링크 각 부시 병렬 조합 → 수직 합성.
    """
    if axle == 'front':
        k_lca_f = float(params.get('f_bush_lca_f', 800.0))
        k_lca_r = float(params.get('f_bush_lca_r', 800.0))
        k_strut  = float(params.get('f_bush_strut', 800.0))
        # LCA 두 부시 병렬, 수직 분량 ~30%
        k_lca_vert  = (k_lca_f + k_lca_r) * 0.30
        # 스트럿 어퍼: axial 방향 전달 ~20%
        k_strut_vert = k_strut * 0.20
        return max(k_lca_vert + k_strut_vert, 50.0)
    else:
        k_trail  = float(params.get('r_bush_trail',  800.0))
        k_upper  = float(params.get('r_bush_upper',  800.0))
        k_low_f  = float(params.get('r_bush_low_f',  800.0))
        k_low_r  = float(params.get('r_bush_low_r',  800.0))
        # 4개 암 부시 수직 분량 ~25%
        k_vert = (k_trail + k_upper + k_low_f + k_low_r) * 0.25
        return max(k_vert, 50.0)


def get_base_params_from_dashboard(sidebar_vals: dict) -> dict:
    """
    대시보드 사이드바 값 dict → ComponentOptimizer용 base_params dict 변환.
    sidebar_vals: 대시보드에서 수집한 파라미터들 (키 이름 매핑 필요)
    """
    return {
        'f_spring':     sidebar_vals.get('f_spring_rate', 28.0),
        'r_spring':     sidebar_vals.get('r_spring_rate', 32.0),
        'f_damp_comp':  sidebar_vals.get('f_damp_comp',   1.5),
        'f_damp_reb':   sidebar_vals.get('f_damp_reb',    3.0),
        'r_damp_comp':  sidebar_vals.get('r_damp_comp',   1.8),
        'r_damp_reb':   sidebar_vals.get('r_damp_reb',    3.5),
        'f_bush_lca_f': sidebar_vals.get('f_bush_lca_front', 800.0),
        'f_bush_lca_r': sidebar_vals.get('f_bush_lca_rear',  800.0),
        'f_bush_strut': sidebar_vals.get('f_bush_strut_upper', 800.0),
        'r_bush_trail': sidebar_vals.get('r_bush_trailing',   800.0),
        'r_bush_upper': sidebar_vals.get('r_bush_upper_arm',  800.0),
        'r_bush_low_f': sidebar_vals.get('r_bush_lower_front', 800.0),
        'r_bush_low_r': sidebar_vals.get('r_bush_lower_rear',  800.0),
        'f_arb':        sidebar_vals.get('k_arb_f', 0.0),
        'r_arb':        sidebar_vals.get('k_arb_r', 0.0),
    }
