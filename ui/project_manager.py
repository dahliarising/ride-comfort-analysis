"""
프로젝트 관리 모듈
- 차량 파라미터, 부품 스펙, 시뮬레이션 설정을 JSON으로 저장/로드
- 프로젝트 단위로 관리하여 비교 분석 가능
"""

import os
import json
import glob
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

PROJECTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'projects')


def ensure_projects_dir():
    os.makedirs(PROJECTS_DIR, exist_ok=True)


def list_projects() -> list:
    ensure_projects_dir()
    files = sorted(glob.glob(os.path.join(PROJECTS_DIR, '*.json')), key=os.path.getmtime, reverse=True)
    projects = []
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            projects.append({
                'filename': os.path.basename(f),
                'path': f,
                'name': data.get('project_name', os.path.basename(f)),
                'vehicle_name': data.get('vehicle', {}).get('name', 'Unknown'),
                'modified': datetime.fromtimestamp(os.path.getmtime(f)).strftime('%Y-%m-%d %H:%M'),
                'description': data.get('description', ''),
            })
        except Exception:
            pass
    return projects


def save_project(project_data: dict, filename: str = None) -> str:
    ensure_projects_dir()
    if filename is None:
        name = project_data.get('project_name', 'project')
        safe_name = "".join(c if c.isalnum() or c in '-_ ' else '_' for c in name)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{safe_name}_{timestamp}.json"

    filepath = os.path.join(PROJECTS_DIR, filename)
    project_data['last_modified'] = datetime.now().isoformat()

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(project_data, f, indent=2, ensure_ascii=False, default=str)

    return filepath


def load_project(filepath: str) -> dict:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def delete_project(filepath: str):
    if os.path.exists(filepath):
        os.remove(filepath)


def build_project_data(
    project_name: str,
    description: str,
    vehicle_params: dict,
    front_susp: dict,
    rear_susp: dict,
    simulation_params: dict,
) -> dict:
    """UI 입력값들을 프로젝트 데이터 구조로 조합"""
    return {
        'project_name': project_name,
        'description': description,
        'created': datetime.now().isoformat(),
        'vehicle': vehicle_params,
        'front_suspension': front_susp,
        'rear_suspension': rear_susp,
        'simulation': simulation_params,
    }


def get_default_vehicle_params() -> dict:
    return {
        'name': 'New Vehicle',
        'model_year': 2025,
        'body_type': 'Sedan',
        'total_mass_kg': 1649.0,
        'front_sprung_mass_kg': 700.0,
        'rear_sprung_mass_kg': 700.0,
        'front_unsprung_mass_per_wheel_kg': 42.0,
        'rear_unsprung_mass_per_wheel_kg': 45.0,
        'passenger_mass_kg': 75.0,
        'wheelbase_mm': 2647.0,
        'front_track_mm': 1558.0,
        'rear_track_mm': 1542.4,
        'cg_to_front_axle_mm': 1111.7,
        'cg_to_rear_axle_mm': 1535.3,
        'cg_height_mm': 550.0,
        'Ixx_roll_kg_m2': 600.0,
        'Iyy_pitch_kg_m2': 2800.0,
        'front_tire_radius_mm': 330.5,
        'rear_tire_radius_mm': 335.9,
        'front_tire_stiffness_N_per_mm': 5660.5,
        'rear_tire_stiffness_N_per_mm': 5247.5,
        'front_tire_width_mm': 225,
        'rear_tire_width_mm': 225,
        'front_tire_aspect_ratio': 45,
        'rear_tire_aspect_ratio': 45,
        'front_rim_diameter_inch': 18,
        'rear_rim_diameter_inch': 18,
    }
