"""
Sobol 전역 민감도 분석
하드포인트/부시/스프링/댐퍼 파라미터의 승차감 영향도 순위 도출
"""

import sys
import os
import numpy as np
import yaml
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_sensitivity_analysis(config_dir: str = 'config',
                              n_samples: int = 64,
                              seed: int = 42,
                              verbose: bool = True):
    """
    Sobol 민감도 분석 실행

    Parameters:
        config_dir: YAML 설정 디렉토리
        n_samples: Saltelli 샘플 수 (총 평가 횟수 ≈ N*(2D+2))
        verbose: 진행 상황 출력

    Returns:
        dict: S1, ST, 파라미터 순위
    """
    try:
        from SALib.sample import saltelli
        from SALib.analyze import sobol
    except ImportError:
        print("SALib 미설치. pip install SALib")
        return None

    # 파라미터 정의
    problem = {
        'num_vars': 12,
        'names': [
            'F_spring_rate',       # 전륜 스프링 레이트
            'R_spring_rate',       # 후륜 스프링 레이트
            'F_damp_comp',         # 전륜 댐퍼 압축
            'F_damp_reb',          # 전륜 댐퍼 리바운드
            'R_damp_comp',         # 후륜 댐퍼 압축
            'R_damp_reb',          # 후륜 댐퍼 리바운드
            'F_bush_LCA_radial',   # 전륜 LCA 부시 래디얼 강성
            'R_bush_trailing',     # 후륜 트레일링암 부시
            'F_strut_lower_Z',     # 전륜 스트럿 하단 Z좌표
            'R_upper_arm_outer_Z', # 후륜 어퍼암 outer Z
            'road_class_idx',      # 노면 등급 (1~4)
            'velocity',            # 주행 속도
        ],
        'bounds': [
            [20.0, 40.0],     # F spring: 20~40 N/mm
            [24.0, 44.0],     # R spring: 24~44 N/mm
            [0.8, 3.0],       # F damp comp: 0.8~3.0 Ns/mm
            [2.0, 7.0],       # F damp reb: 2~7 Ns/mm
            [1.0, 3.5],       # R damp comp
            [2.5, 7.5],       # R damp reb
            [500.0, 1500.0],  # F bush LCA radial
            [600.0, 1800.0],  # R bush trailing
            [280.0, 340.0],   # F strut_lower Z [mm]
            [330.0, 390.0],   # R upper_arm_outer Z [mm]
            [1.0, 4.0],       # road class index (1=A, 4=D)
            [40.0, 120.0],    # velocity [km/h]
        ]
    }

    # Saltelli 샘플링
    param_values = saltelli.sample(problem, n_samples, seed=seed)
    n_evals = len(param_values)

    if verbose:
        print(f"Sobol 민감도 분석: {n_evals} 평가 실행")
        print(f"파라미터 {problem['num_vars']}개, 샘플 {n_samples}")

    # 각 샘플에 대해 승차감 점수 계산
    Y = np.zeros(n_evals)

    for i, params in enumerate(param_values):
        if verbose and i % 50 == 0:
            print(f"  [{i+1}/{n_evals}] ...")

        try:
            score = _evaluate_single(params, config_dir)
            Y[i] = score
        except Exception as e:
            Y[i] = 5.0  # 기본값 (오류 시)
            if verbose and i < 5:
                print(f"  Warning at eval {i}: {e}")

    if verbose:
        print(f"  평가 완료. Y 범위: [{Y.min():.2f}, {Y.max():.2f}]")

    # Sobol 분석
    Si = sobol.analyze(problem, Y, print_to_console=verbose)

    # 결과 정리
    results = {
        'S1': dict(zip(problem['names'], Si['S1'])),
        'ST': dict(zip(problem['names'], Si['ST'])),
        'S1_conf': dict(zip(problem['names'], Si['S1_conf'])),
        'ST_conf': dict(zip(problem['names'], Si['ST_conf'])),
    }

    # 순위 (ST 기준)
    ranked = sorted(results['ST'].items(), key=lambda x: abs(x[1]), reverse=True)
    results['ranking'] = [(name, val) for name, val in ranked]

    if verbose:
        print("\n=== 민감도 순위 (Total Order) ===")
        for rank, (name, val) in enumerate(ranked, 1):
            bar = '█' * int(abs(val) * 50)
            print(f"  {rank:2d}. {name:25s} ST={val:+.4f} {bar}")

    return results


def _evaluate_single(params, config_dir):
    """단일 파라미터 세트 평가 → 승차감 점수"""
    from main import load_config, create_bushing_sets
    from vehicle.kinematics.macpherson import MacPhersonKinematics
    from vehicle.kinematics.multilink import MultiLinkKinematics
    from vehicle.compliance.compliance_test import ComplianceAnalyzer
    from vehicle.dynamics.full_car import FullCarRideModel, FullCarParams
    from road.road_profile import generate_iso8608_road_fft
    from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer

    front_cfg, rear_cfg, veh_cfg = load_config(config_dir)

    # 파라미터 적용
    front_cfg['spring']['rate_N_per_mm'] = params[0]
    rear_cfg['spring']['rate_N_per_mm'] = params[1]
    front_cfg['damper']['compression_Ns_per_mm'] = params[2]
    front_cfg['damper']['rebound_Ns_per_mm'] = params[3]
    rear_cfg['damper']['compression_Ns_per_mm'] = params[4]
    rear_cfg['damper']['rebound_Ns_per_mm'] = params[5]
    front_cfg['bushings']['LCA_front']['k_radial_y'] = params[6]
    front_cfg['bushings']['LCA_front']['k_radial_z'] = params[6]
    rear_cfg['bushings']['trailing_arm']['k_radial_y'] = params[7]
    front_cfg['hardpoints']['strut_lower'][2] = params[8]
    rear_cfg['hardpoints']['upper_arm_outer'][2] = params[9]

    road_classes = ['A', 'B', 'C', 'D']
    road_class = road_classes[min(3, max(0, int(params[10]) - 1))]
    velocity = params[11]

    # 간소화 K&C (정적 위치만)
    front_kin = MacPhersonKinematics(front_cfg['hardpoints'])
    rear_kin = MultiLinkKinematics(rear_cfg['hardpoints'])

    f_static = front_kin.solve_position(0.0)
    r_static = rear_kin.solve_position(0.0)

    f_mr = f_static.motion_ratio if (f_static.error is None and f_static.motion_ratio > 0.1) else 0.7
    r_mr = r_static.motion_ratio if (r_static.error is None and r_static.motion_ratio > 0.1) else 0.65

    # 등가 파라미터 (간소화)
    f_wheel_rate = params[0] * f_mr ** 2
    r_wheel_rate = params[1] * r_mr ** 2
    f_damp = (params[2] + params[3]) / 2 * f_mr ** 2
    r_damp = (params[4] + params[5]) / 2 * r_mr ** 2

    # 모델 생성
    v = veh_cfg['vehicle']
    model_params = FullCarParams(
        m_s=v['total_mass_kg'] - 174,
        I_xx=v['Ixx_roll_kg_m2'],
        I_yy=v['Iyy_pitch_kg_m2'],
        a=v['cg_to_front_axle_mm'] / 1000.0,
        b=v['cg_to_rear_axle_mm'] / 1000.0,
        tf=v['front_track_mm'] / 2000.0,
        tr=v['rear_track_mm'] / 2000.0,
        k_s=np.array([f_wheel_rate, f_wheel_rate, r_wheel_rate, r_wheel_rate]) * 1000,
        c_s=np.array([f_damp, f_damp, r_damp, r_damp]) * 1000,
    )

    ride_model = FullCarRideModel(model_params)

    # 노면 (짧은 시뮬레이션)
    dt = 0.002  # 빠르게
    duration = 5.0
    road = generate_iso8608_road_fft(road_class, velocity, duration, dt)

    wb = (v['cg_to_front_axle_mm'] + v['cg_to_rear_axle_mm']) / 1000.0
    v_ms = velocity / 3.6
    delay = int(wb / v_ms / dt) if v_ms > 0 else 0

    road_4w = np.zeros((4, len(road.elevation_m)))
    road_4w[0] = road.elevation_m
    road_4w[1] = road.elevation_m
    if delay > 0 and delay < len(road.elevation_m):
        road_4w[2, delay:] = road.elevation_m[:-delay]
        road_4w[3, delay:] = road.elevation_m[:-delay]

    sim = ride_model.simulate(road_4w, road.time_s)

    evaluator = ISO2631Evaluator(fs=1.0 / dt)
    iso_result = evaluator.evaluate(sim.accel_cg_z, weighting='Wk')
    scorer = RideComfortScorer()
    score = scorer.score(iso_result)

    return score['total_score']


if __name__ == '__main__':
    results = run_sensitivity_analysis(n_samples=64, verbose=True)
