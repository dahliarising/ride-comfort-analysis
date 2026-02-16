"""
통합 분석 파이프라인
하드포인트 → K&C → Compliance → 등가파라미터 → Ride 시뮬레이션 → 평가

사용법:
    python main.py                      # 기본 분석 실행
    python main.py --ui                 # NiceGUI 대시보드 실행
    python main.py --sweep              # 파라미터 스윕 실행
"""

import sys
import os
import yaml
import numpy as np

# 프로젝트 루트를 path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vehicle.kinematics.macpherson import MacPhersonKinematics
from vehicle.kinematics.multilink import MultiLinkKinematics
from vehicle.components.bushing import (
    BushingProperties, BushingSetMacPherson, BushingSetMultiLink,
    create_bushing_from_yaml,
)
from vehicle.components.spring_damper import SpringModel, DamperModel
from vehicle.compliance.compliance_test import ComplianceAnalyzer
from vehicle.dynamics.full_car import FullCarRideModel, FullCarParams
from road.road_profile import (
    generate_iso8608_road_fft, generate_bump, generate_combined_road,
)
from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer


def load_config(config_dir: str = 'config'):
    """YAML 설정 파일 로드"""
    with open(os.path.join(config_dir, 'front_macpherson.yaml'), 'r') as f:
        front_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'rear_multilink.yaml'), 'r') as f:
        rear_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'vehicle.yaml'), 'r') as f:
        veh_cfg = yaml.safe_load(f)
    return front_cfg, rear_cfg, veh_cfg


def create_bushing_sets(front_cfg, rear_cfg):
    """설정에서 부시 세트 생성 (YAML 또는 CSV 모두 지원)"""
    f_hp = front_cfg['hardpoints']
    f_bush = front_cfg['bushings']

    # 서브프레임 부시 (있으면 사용, 없으면 기본값)
    def _get_bush(bushings, key, default_loc):
        if key in bushings:
            return create_bushing_from_yaml(bushings[key], key, np.array(default_loc))
        # 기본 소프트 부시
        return create_bushing_from_yaml(
            {'k_axial': 200, 'k_radial_y': 500, 'k_radial_z': 500,
             'hardening_disp_mm': 5.0, 'hardening_factor': 2.0},
            key, np.array(default_loc))

    # 서브프레임 위치 추정
    sf_front_loc = f_hp.get('subframe_front', f_hp.get('LCA_front_inner', [0, 400, 350]))
    sf_rear_loc = f_hp.get('subframe_rear', f_hp.get('LCA_rear_inner', [300, 400, 350]))

    front_bushings = BushingSetMacPherson(
        lca_front=create_bushing_from_yaml(
            f_bush['LCA_front'], 'LCA_front', np.array(f_hp['LCA_front_inner'])),
        lca_rear=create_bushing_from_yaml(
            f_bush['LCA_rear'], 'LCA_rear', np.array(f_hp['LCA_rear_inner'])),
        strut_upper=create_bushing_from_yaml(
            f_bush['strut_upper'], 'strut_upper', np.array(f_hp['strut_upper'])),
        subframe_front=_get_bush(f_bush, 'subframe_front', sf_front_loc),
        subframe_rear=_get_bush(f_bush, 'subframe_rear', sf_rear_loc),
    )

    r_hp = rear_cfg['hardpoints']
    r_bush = rear_cfg['bushings']
    r_sf_front = r_hp.get('subframe_front', r_hp.get('trailing_arm_front_inner', [150, 200, 360]))
    r_sf_rear = r_hp.get('subframe_rear', r_hp.get('upper_arm_inner', [-100, 400, 520]))

    rear_bushings = BushingSetMultiLink(
        trailing_arm=create_bushing_from_yaml(
            r_bush['trailing_arm'], 'trailing_arm',
            np.array(r_hp['trailing_arm_front_inner'])),
        upper_arm=create_bushing_from_yaml(
            r_bush['upper_arm'], 'upper_arm', np.array(r_hp['upper_arm_inner'])),
        lower_front_arm=create_bushing_from_yaml(
            r_bush['lower_front_arm'], 'lower_front_arm',
            np.array(r_hp['lower_front_arm_inner'])),
        lower_rear_arm=create_bushing_from_yaml(
            r_bush['lower_rear_arm'], 'lower_rear_arm',
            np.array(r_hp['lower_rear_arm_inner'])),
        subframe_front=_get_bush(r_bush, 'subframe_front', r_sf_front),
        subframe_rear=_get_bush(r_bush, 'subframe_rear', r_sf_rear),
    )

    return front_bushings, rear_bushings


def run_full_analysis(config_dir: str = 'config', verbose: bool = True,
                      csv_dir: str = None):
    """
    전체 분석 파이프라인 실행

    Args:
        config_dir: YAML 설정 디렉토리 (csv_dir 미지정 시 사용)
        csv_dir: CSV 데이터 디렉토리 (지정 시 CSV → YAML 자동 변환)

    Returns:
        dict: 모든 분석 결과
    """
    if verbose:
        print("=" * 70)
        print("  차량 승차감 분석 파이프라인")
        print("  전륜: 맥퍼슨 스트럿 / 후륜: 멀티링크 (4-Arm)")
        print("=" * 70)

    # ── 1. 설정 로드 ──
    if csv_dir and os.path.exists(csv_dir):
        from data.csv_loader import csv_to_yaml
        if verbose:
            print(f"\n[1/6] CSV 데이터 로드 중 ({csv_dir})")
        csv_to_yaml(csv_dir, config_dir, verbose=verbose)
        front_cfg, rear_cfg, veh_cfg = load_config(config_dir)
        if verbose:
            print(f"      Wheelbase: {veh_cfg['vehicle']['wheelbase_mm']:.0f}mm")
            print(f"      FR Spring: {front_cfg['spring']['rate_N_per_mm']:.0f} N/mm")
            print(f"      RR Spring: {rear_cfg['spring']['rate_N_per_mm']:.0f} N/mm")
            print(f"      FR Damper: Reb {front_cfg['damper']['rebound_Ns_per_mm']:.2f} / Comp {front_cfg['damper']['compression_Ns_per_mm']:.2f} Ns/mm")
            print(f"      RR Damper: Reb {rear_cfg['damper']['rebound_Ns_per_mm']:.2f} / Comp {rear_cfg['damper']['compression_Ns_per_mm']:.2f} Ns/mm")
    else:
        front_cfg, rear_cfg, veh_cfg = load_config(config_dir)
        if verbose:
            print("\n[1/6] 설정 파일 로드 완료")

    # ── 2. K&C 키네마틱 해석 ──
    if verbose:
        print("[2/6] K&C 키네마틱 해석...")

    front_kin = MacPhersonKinematics(front_cfg['hardpoints'])
    rear_kin = MultiLinkKinematics(rear_cfg['hardpoints'])

    front_kc = front_kin.sweep_wheel_travel((-80, 80), steps=81)
    rear_kc = rear_kin.sweep_wheel_travel((-80, 80), steps=81)

    # 성공/실패 카운트
    f_ok = sum(1 for r in front_kc if r.error is None)
    r_ok = sum(1 for r in rear_kc if r.error is None)
    if verbose:
        print(f"    전륜 K&C: {f_ok}/{len(front_kc)} 포인트 수렴")
        print(f"    후륜 K&C: {r_ok}/{len(rear_kc)} 포인트 수렴")

    # 정적 위치(travel=0) 결과 추출
    front_static = next((r for r in front_kc if abs(r.wheel_travel_mm) < 0.5), front_kc[len(front_kc)//2])
    rear_static = next((r for r in rear_kc if abs(r.wheel_travel_mm) < 0.5), rear_kc[len(rear_kc)//2])

    if verbose:
        print(f"    전륜 Motion Ratio: {front_static.motion_ratio:.3f}")
        if hasattr(rear_static, 'motion_ratio'):
            print(f"    후륜 Motion Ratio: {rear_static.motion_ratio:.3f}")
        if front_static.roll_center_height_mm is not None:
            print(f"    전륜 Roll Center Height: {front_static.roll_center_height_mm:.1f} mm")
        if rear_static.roll_center_height_mm is not None:
            print(f"    후륜 Roll Center Height: {rear_static.roll_center_height_mm:.1f} mm")

    # ── 3. Compliance 해석 ──
    if verbose:
        print("[3/6] Compliance 해석...")

    front_bushings, rear_bushings = create_bushing_sets(front_cfg, rear_cfg)

    front_comp = ComplianceAnalyzer(front_bushings, front_cfg['hardpoints'], 'macpherson')
    rear_comp = ComplianceAnalyzer(rear_bushings, rear_cfg['hardpoints'], 'multilink')

    front_lat = front_comp.run_lateral_force_test()
    rear_lat = rear_comp.run_lateral_force_test()
    front_long = front_comp.run_longitudinal_force_test()
    rear_long = rear_comp.run_longitudinal_force_test()

    if verbose:
        print(f"    전륜 횡방향 강성: {front_lat.lateral_stiffness_N_per_mm:.1f} N/mm")
        print(f"    후륜 횡방향 강성: {rear_lat.lateral_stiffness_N_per_mm:.1f} N/mm")
        print(f"    전륜 캠버 Compliance: {front_lat.camber_compliance_deg_per_kN:.3f} deg/kN")
        print(f"    후륜 캠버 Compliance: {rear_lat.camber_compliance_deg_per_kN:.3f} deg/kN")
        print(f"    전륜 토 Compliance: {front_lat.toe_compliance_deg_per_kN:.3f} deg/kN")
        print(f"    후륜 토 Compliance: {rear_lat.toe_compliance_deg_per_kN:.3f} deg/kN")

    # ── 4. 등가 파라미터 산출 ──
    if verbose:
        print("[4/6] 등가 파라미터 산출...")

    f_spring = front_cfg['spring']['rate_N_per_mm']
    f_damp_c = front_cfg['damper']['compression_Ns_per_mm']
    f_damp_r = front_cfg['damper']['rebound_Ns_per_mm']
    f_mr = front_static.motion_ratio if front_static.motion_ratio > 0 else 0.7

    r_spring = rear_cfg['spring']['rate_N_per_mm']
    r_damp_c = rear_cfg['damper']['compression_Ns_per_mm']
    r_damp_r = rear_cfg['damper']['rebound_Ns_per_mm']
    r_mr = rear_static.motion_ratio if rear_static.motion_ratio > 0 else 0.65

    front_eff = front_comp.get_effective_rates(f_spring, f_damp_c, f_damp_r, f_mr)
    rear_eff = rear_comp.get_effective_rates(r_spring, r_damp_c, r_damp_r, r_mr)

    if verbose:
        print(f"    전륜 등가 Wheel Rate: {front_eff['effective_spring_rate_N_per_mm']:.1f} N/mm")
        print(f"    전륜 부시 포함 Wheel Rate: {front_eff['effective_wheel_rate_with_bush_N_per_mm']:.1f} N/mm")
        print(f"    전륜 부시 강성 감소: {front_eff['bush_reduction_pct']:.1f}%")
        print(f"    후륜 등가 Wheel Rate: {rear_eff['effective_spring_rate_N_per_mm']:.1f} N/mm")
        print(f"    후륜 부시 포함 Wheel Rate: {rear_eff['effective_wheel_rate_with_bush_N_per_mm']:.1f} N/mm")
        print(f"    후륜 부시 강성 감소: {rear_eff['bush_reduction_pct']:.1f}%")

    # ── 5. Ride 시뮬레이션 ──
    if verbose:
        print("[5/6] Ride 시뮬레이션...")

    sim_cfg = veh_cfg['simulation']
    road_cfg = veh_cfg.get('road', sim_cfg)  # CSV는 simulation에 통합

    road_class = road_cfg.get('default_class', road_cfg.get('road_class',
                 road_cfg.get('default_road_class', 'B')))
    speed_kmh = road_cfg.get('speed_kmh', road_cfg.get('velocity_kmh',
                road_cfg.get('default_velocity_kmh', 80.0)))
    duration_s = sim_cfg.get('duration_s', sim_cfg.get('default_duration_s', 10.0))
    dt_s = sim_cfg.get('dt_s', sim_cfg.get('default_dt_s', 0.001))

    # 노면 생성
    road = generate_iso8608_road_fft(
        road_class=road_class,
        velocity_kmh=speed_kmh,
        duration_s=duration_s,
        dt_s=dt_s,
    )

    if verbose:
        print(f"    노면: ISO 8608 Class {road_class}, "
              f"{speed_kmh} km/h, {duration_s}s")

    # 4휠 노면 입력 (동일 프로파일, 시간 지연 적용)
    wheelbase = (veh_cfg['vehicle']['cg_to_front_axle_mm'] +
                 veh_cfg['vehicle']['cg_to_rear_axle_mm']) / 1000.0
    v = speed_kmh / 3.6
    delay_samples = int(wheelbase / v / dt_s) if v > 0 else 0

    road_4wheel = np.zeros((4, len(road.elevation_m)))
    road_4wheel[0] = road.elevation_m  # FL
    road_4wheel[1] = road.elevation_m  # FR (좌우 동일 — 간이)
    # 후륜: 전륜 대비 시간 지연
    road_4wheel[2, delay_samples:] = road.elevation_m[:-delay_samples] if delay_samples > 0 else road.elevation_m
    road_4wheel[3, delay_samples:] = road.elevation_m[:-delay_samples] if delay_samples > 0 else road.elevation_m

    # Full Car 모델 생성 & 시뮬레이션
    ride_model = FullCarRideModel.from_config(
        os.path.join(config_dir, 'vehicle.yaml'),
        front_eff, rear_eff,
        damper_comp_f=front_cfg['damper'].get('fv_curve_comp'),
        damper_reb_f=front_cfg['damper'].get('fv_curve_reb'),
        damper_comp_r=rear_cfg['damper'].get('fv_curve_comp'),
        damper_reb_r=rear_cfg['damper'].get('fv_curve_reb'),
    )

    sim_result = ride_model.simulate(
        road_inputs=road_4wheel,
        time=road.time_s,
        method=sim_cfg.get('solver', 'RK45'),
    )

    if verbose:
        print(f"    시뮬레이션 완료: {len(sim_result.time_s)} 스텝")

    # ── 6. ISO 2631 평가 ──
    if verbose:
        print("[6/6] ISO 2631 승차감 평가...")

    evaluator = ISO2631Evaluator(fs=1.0 / dt_s)
    scorer = RideComfortScorer()

    # CG 수직 가속도 평가
    iso_result = evaluator.evaluate(sim_result.accel_cg_z, weighting='Wk')
    score = scorer.score(iso_result)

    # SEAT Factor
    seat_result = evaluator.compute_seat_factor(
        sim_result.accel_seat_z, sim_result.accel_floor_z
    )

    if verbose:
        print(f"\n{'='*70}")
        print(f"  분석 결과 요약")
        print(f"{'='*70}")
        print(f"  ISO 2631 가중 RMS: {iso_result.rms:.4f} m/s²")
        print(f"  VDV: {iso_result.vdv:.4f} m/s^1.75")
        print(f"  Crest Factor: {iso_result.crest_factor:.2f}")
        print(f"  쾌적성: {iso_result.comfort_level}")
        print(f"  SEAT Factor: {seat_result['seat_factor']:.3f}")
        print(f"")
        print(f"  종합 점수: {score['total_score']} / 10")
        print(f"  등급: {score['grade']}")
        print(f"")
        print(f"  세부 점수:")
        for k, v in score['sub_scores'].items():
            print(f"    {k}: {v}")
        print(f"{'='*70}")

    return {
        'config': {'front': front_cfg, 'rear': rear_cfg, 'vehicle': veh_cfg},
        'kc': {'front': front_kc, 'rear': rear_kc},
        'kc_static': {'front': front_static, 'rear': rear_static},
        'compliance': {
            'front_lateral': front_lat,
            'rear_lateral': rear_lat,
            'front_longitudinal': front_long,
            'rear_longitudinal': rear_long,
        },
        'effective_rates': {'front': front_eff, 'rear': rear_eff},
        'road': road,
        'simulation': sim_result,
        'iso2631': iso_result,
        'seat_factor': seat_result,
        'score': score,
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='차량 승차감 분석')
    parser.add_argument('--ui', action='store_true', help='NiceGUI 대시보드 실행')
    parser.add_argument('--sweep', action='store_true', help='파라미터 스윕 실행')
    parser.add_argument('--config', default='config', help='YAML 설정 디렉토리')
    parser.add_argument('--csv', default=None, help='CSV 데이터 디렉토리 (YAML 대신 사용)')
    args = parser.parse_args()

    if args.ui:
        from ui.dashboard import run_dashboard
        run_dashboard(args.config)
    elif args.sweep:
        print("파라미터 스윕 모드 (TBD)")
    else:
        results = run_full_analysis(args.config, verbose=True, csv_dir=args.csv)
        print("\n분석 완료. 결과를 results 변수에 저장했습니다.")
