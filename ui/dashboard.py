"""
Streamlit 기반 승차감 분석 대시보드 v3

Features:
- 프로젝트 관리 (저장/로드/비교)
- 아름다운 UI 디자인 (glassmorphism, gradient)
- 차량 제원/부품 통합 입력
- GitHub 인기 모델 참조: transmissibility, natural frequency
- 전체 분석 파이프라인 Streamlit 내 실행

실행:
    streamlit run ui/dashboard.py
"""

import os
import sys
import io
import json
import numpy as np
import pandas as pd
from copy import deepcopy

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui.project_manager import (
    list_projects, save_project, load_project, delete_project,
    build_project_data, get_default_vehicle_params, PROJECTS_DIR, ensure_projects_dir,
)
from ui.theory_page import render_theory_page
from ui.custom_workspace import render_custom_workspace
from ui.optimizer_tab import render_optimizer_tab

# ══════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════

st.set_page_config(
    page_title="Ride Comfort Studio",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

.stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #0f172a 0%, #1e293b 40%, #0f172a 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid rgba(99,102,241,0.2);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.main-header {
    background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(139,92,246,0.12) 50%, rgba(59,130,246,0.1) 100%);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    background: linear-gradient(135deg, #818cf8 0%, #a78bfa 40%, #60a5fa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2rem; font-weight: 700; margin: 0; letter-spacing: -0.02em;
}
.main-header .subtitle { color: rgba(148,163,184,0.9); font-size: 0.85rem; margin-top: 0.3rem; }

.glass-card {
    background: rgba(30,41,59,0.6);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.glass-card h3 { color: #a5b4fc; font-size: 1rem; font-weight: 600; margin-bottom: 0.5rem; }
.glass-card p, .glass-card span { color: #cbd5e1; }

.score-display { text-align: center; padding: 1.5rem; }
.score-number { font-size: 3.5rem; font-weight: 700; line-height: 1; }
.score-label { color: #94a3b8; font-size: 0.85rem; margin-top: 0.3rem; }
.grade-badge {
    display: inline-block; padding: 0.3rem 1rem; border-radius: 20px;
    font-weight: 600; font-size: 0.9rem; margin-top: 0.5rem;
}

.metric-row { display: flex; gap: 0.8rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-card {
    flex: 1; min-width: 140px;
    background: rgba(30,41,59,0.5);
    border: 1px solid rgba(99,102,241,0.12);
    border-radius: 10px; padding: 0.8rem 1rem; text-align: center;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    border-color: rgba(99,102,241,0.35) !important;
    box-shadow: 0 4px 16px rgba(99,102,241,0.15);
}
.metric-card .value { font-size: 1.3rem; font-weight: 600; color: #e2e8f0; }
.metric-card .label { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }

.section-header {
    color: #a5b4fc; font-size: 1.1rem; font-weight: 600;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid rgba(99,102,241,0.2);
    margin: 1.2rem 0 0.8rem 0;
}

[data-testid="stTabs"] button { color: #94a3b8 !important; border-bottom: 2px solid transparent !important; font-weight: 500 !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #818cf8 !important; border-bottom: 2px solid #818cf8 !important; }
[data-testid="stTabs"] button:hover { color: #a5b4fc !important; }

[data-testid="stNumberInput"] label, [data-testid="stSelectbox"] label,
[data-testid="stSlider"] label, [data-testid="stTextInput"] label,
[data-testid="stTextArea"] label { color: #cbd5e1 !important; font-size: 0.82rem !important; }

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    border: none !important; box-shadow: 0 4px 12px rgba(99,102,241,0.3) !important;
}
.stButton > button[kind="primary"]:hover { box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important; transform: translateY(-1px) !important; }

[data-testid="stExpander"] { background: rgba(30,41,59,0.4); border: 1px solid rgba(99,102,241,0.1); border-radius: 8px; }

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(15,23,42,0.5); }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.3); border-radius: 3px; }

.project-card {
    background: rgba(30,41,59,0.5); border: 1px solid rgba(99,102,241,0.15);
    border-radius: 10px; padding: 1rem; margin-bottom: 0.6rem;
}
.project-card .name { font-weight: 600; color: #e2e8f0; font-size: 0.95rem; }
.project-card .meta { color: #64748b; font-size: 0.75rem; }

#MainMenu {visibility: hidden;} footer {visibility: hidden;}
header[data-testid="stHeader"] { background: rgba(15,23,42,0.8); backdrop-filter: blur(10px); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# PLOTLY THEME
# ══════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(15,23,42,0.5)',
    font=dict(color='#cbd5e1', family='Inter, sans-serif', size=11),
    xaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'),
    yaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'),
    legend=dict(bgcolor='rgba(30,41,59,0.6)', bordercolor='rgba(99,102,241,0.15)', font=dict(size=10)),
    margin=dict(l=50, r=20, t=35, b=40),
)

COLORS = {
    'primary': '#818cf8', 'secondary': '#a78bfa', 'accent': '#60a5fa',
    'success': '#34d399', 'warning': '#fbbf24', 'danger': '#f87171',
    'front': '#60a5fa', 'rear': '#f87171',
}

def apply_plotly_theme(fig, height=380):
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    return fig

def grade_color(score):
    if score >= 8.5: return '#34d399'
    elif score >= 7.5: return '#60a5fa'
    elif score >= 6.5: return '#818cf8'
    elif score >= 5.0: return '#fbbf24'
    elif score >= 3.5: return '#fb923c'
    return '#f87171'


# ══════════════════════════════════════════════
# TRANSMISSIBILITY (from GitHub refs: nrsyed/half-car)
# ══════════════════════════════════════════════

def compute_transmissibility(k_s, c_s, k_t, c_t, m_s, m_u, freq_range=(0.5, 50), n_points=500):
    freq = np.linspace(freq_range[0], freq_range[1], n_points)
    omega = 2 * np.pi * freq
    T_body = np.zeros(n_points)
    T_wheel = np.zeros(n_points)
    for i, w in enumerate(omega):
        s = 1j * w
        Z_s = k_s + c_s * s
        Z_t = k_t + c_t * s
        denom = (m_s * s**2 + Z_s) * (m_u * s**2 + Z_s + Z_t) - Z_s**2
        if abs(denom) > 1e-30:
            T_body[i] = abs((Z_s * Z_t) / denom)
            T_wheel[i] = abs((Z_t * (m_s * s**2 + Z_s)) / denom)
    return freq, T_body, T_wheel


def build_transmissibility_plot(results):
    if results is None:
        return apply_plotly_theme(go.Figure())
    veh = results['config']['vehicle']['vehicle']
    feff = results['effective_rates']['front']
    reff = results['effective_rates']['rear']
    m_s = veh['total_mass_kg'] - (veh.get('front_unsprung_mass_per_wheel_kg', 42)*2 + veh.get('rear_unsprung_mass_per_wheel_kg', 45)*2)
    a = veh['cg_to_front_axle_mm'] / 1000.0
    b = veh['cg_to_rear_axle_mm'] / 1000.0
    L = a + b

    k_sf = feff['effective_wheel_rate_with_bush_N_per_mm'] * 1000
    k_sr = reff['effective_wheel_rate_with_bush_N_per_mm'] * 1000
    c_sf = (feff['effective_damping_comp_Ns_per_mm'] + feff['effective_damping_reb_Ns_per_mm']) / 2 * 1000
    c_sr = (reff['effective_damping_comp_Ns_per_mm'] + reff['effective_damping_reb_Ns_per_mm']) / 2 * 1000
    k_tf = veh.get('front_tire_stiffness_N_per_mm', 200) * 1000
    k_tr = veh.get('rear_tire_stiffness_N_per_mm', 200) * 1000

    freq_f, Tb_f, Tw_f = compute_transmissibility(k_sf, c_sf, k_tf, 200, m_s*b/L/2, veh.get('front_unsprung_mass_per_wheel_kg', 42))
    freq_r, Tb_r, Tw_r = compute_transmissibility(k_sr, c_sr, k_tr, 200, m_s*a/L/2, veh.get('rear_unsprung_mass_per_wheel_kg', 45))

    fig = make_subplots(rows=1, cols=2, subplot_titles=['Body Transmissibility', 'Wheel Transmissibility'])
    fig.add_trace(go.Scatter(x=freq_f, y=Tb_f, name='Front', line=dict(color=COLORS['front'], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=freq_r, y=Tb_r, name='Rear', line=dict(color=COLORS['rear'], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=freq_f, y=Tw_f, name='Front', line=dict(color=COLORS['front'], width=2), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=freq_r, y=Tw_r, name='Rear', line=dict(color=COLORS['rear'], width=2), showlegend=False), 1, 2)
    for col in [1, 2]:
        fig.add_hline(y=1.0, line_dash='dot', line_color='rgba(148,163,184,0.3)', row=1, col=col)
    fig.update_xaxes(title_text='Frequency [Hz]', type='log', row=1, col=1)
    fig.update_xaxes(title_text='Frequency [Hz]', type='log', row=1, col=2)
    fig.update_yaxes(title_text='Transmissibility', type='log', row=1, col=1)
    fig.update_yaxes(title_text='Transmissibility', type='log', row=1, col=2)
    return apply_plotly_theme(fig, 400)


# ══════════════════════════════════════════════
# COMPONENT CURVES
# ══════════════════════════════════════════════

def build_spring_ld_curve(rate, free_len, preload, bs_gap, bs_rate, reb_gap, reb_rate):
    from vehicle.components.spring_damper import SpringModel
    spring = SpringModel(rate_N_per_mm=rate, free_length_mm=free_len, preload_mm=preload,
        bumpstop_gap_mm=bs_gap, bumpstop_rate_N_per_mm=bs_rate,
        rebound_stop_gap_mm=reb_gap, rebound_stop_rate_N_per_mm=reb_rate)
    comp = np.linspace(-reb_gap - 20, bs_gap + 30, 300)
    force = np.array([spring.force(c) for c in comp])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=comp, y=force, mode='lines', line=dict(color=COLORS['success'], width=2.5), name='Spring'))
    fig.add_vline(x=bs_gap, line_dash="dash", line_color=COLORS['danger'], annotation_text="BS", annotation_font_color=COLORS['danger'])
    fig.add_vline(x=-reb_gap, line_dash="dash", line_color=COLORS['warning'], annotation_text="RS", annotation_font_color=COLORS['warning'])
    fig.update_layout(xaxis_title='Compression [mm]', yaxis_title='Force [N]')
    return apply_plotly_theme(fig, 320)


def build_damper_force_curve(comp_c, reb_c, blowoff_v, blowoff_ratio, fv_comp=None, fv_reb=None):
    from vehicle.components.spring_damper import DamperModel
    damper = DamperModel(compression_Ns_per_mm=comp_c, rebound_Ns_per_mm=reb_c,
        blowoff_velocity_mm_s=blowoff_v, blowoff_ratio=blowoff_ratio)
    vel = np.linspace(-400, 400, 500)
    force = np.array([damper.force(v) for v in vel])
    fig = go.Figure()
    has_csv = bool(fv_comp) or bool(fv_reb)
    dash = 'dash' if has_csv else None
    if fv_comp:
        fig.add_trace(go.Scatter(x=[v*1000 for v,_ in fv_comp], y=[f for _,f in fv_comp],
            mode='lines+markers', line=dict(color=COLORS['danger'], width=2.5), marker=dict(size=4), name='Comp (CSV)'))
    if fv_reb:
        fig.add_trace(go.Scatter(x=[-v*1000 for v,_ in fv_reb], y=[-f for _,f in fv_reb],
            mode='lines+markers', line=dict(color=COLORS['accent'], width=2.5), marker=dict(size=4), name='Reb (CSV)'))
    fig.add_trace(go.Scatter(x=vel[vel>=0], y=force[vel>=0], mode='lines', line=dict(color=COLORS['danger'], width=2, dash=dash), name='Comp (Model)'))
    fig.add_trace(go.Scatter(x=vel[vel<0], y=force[vel<0], mode='lines', line=dict(color=COLORS['accent'], width=2, dash=dash), name='Reb (Model)'))
    fig.update_layout(xaxis_title='Velocity [mm/s]', yaxis_title='Force [N]')
    return apply_plotly_theme(fig, 320)


def build_bushing_stiffness_curve(k_ax, k_ry, k_rz, harden_disp, harden_factor):
    from vehicle.components.bushing import BushingProperties
    bush = BushingProperties(name='temp', location=np.zeros(3), k_axial=k_ax, k_radial_y=k_ry, k_radial_z=k_rz,
        hardening_disp_mm=harden_disp, hardening_factor=harden_factor)
    disp = np.linspace(-15, 15, 200)
    f_ax = np.array([bush.force_static(np.array([d,0,0]))[0] for d in disp])
    f_ry = np.array([bush.force_static(np.array([0,d,0]))[1] for d in disp])
    f_rz = np.array([bush.force_static(np.array([0,0,d]))[2] for d in disp])
    fig = make_subplots(rows=1, cols=3, subplot_titles=['Axial X', 'Radial Y', 'Radial Z'])
    fig.add_trace(go.Scatter(x=disp, y=f_ax, line=dict(color=COLORS['accent'], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=disp, y=f_ry, line=dict(color=COLORS['danger'], width=2)), 1, 2)
    fig.add_trace(go.Scatter(x=disp, y=f_rz, line=dict(color=COLORS['success'], width=2)), 1, 3)
    for c in range(1,4):
        fig.update_xaxes(title_text='Disp [mm]', row=1, col=c)
        fig.update_yaxes(title_text='Force [N]', row=1, col=c)
    fig.update_layout(showlegend=False)
    return apply_plotly_theme(fig, 300)


def build_arb_curve(k_arb_N_per_mm, max_d=40.0):
    disp = np.linspace(-max_d, max_d, 100)
    fig = go.Figure(go.Scatter(x=disp, y=k_arb_N_per_mm*disp, line=dict(color=COLORS['secondary'], width=2.5)))
    fig.update_layout(xaxis_title='Deflection [mm]', yaxis_title='Force [N]')
    return apply_plotly_theme(fig, 280)


# ══════════════════════════════════════════════
# K&C VIEWERS
# ══════════════════════════════════════════════

def _add_2d_links(fig, hp, x_idx, y_idx, row, col, links, muted=False, wc_override=None):
    for name, k1, k2, color in links:
        lc = 'rgba(100,116,139,0.3)' if muted else color
        fig.add_trace(go.Scatter(
            x=[hp[k1][x_idx], hp[k2][x_idx]], y=[hp[k1][y_idx], hp[k2][y_idx]],
            mode='lines+markers', line=dict(color=lc, width=3),
            marker=dict(size=4, color=lc), name=name, showlegend=False), row, col)
    wc = wc_override if wc_override is not None else hp['wheel_center']
    wc_color = 'rgba(100,116,139,0.3)' if muted else '#e2e8f0'
    fig.add_trace(go.Scatter(x=[wc[x_idx]], y=[wc[y_idx]], mode='markers',
        marker=dict(size=8, color=wc_color, symbol='diamond'), showlegend=False), row, col)

FRONT_LINKS = [
    ('LCA Front', 'LCA_front_inner', 'LCA_outer', COLORS['accent']),
    ('LCA Rear', 'LCA_rear_inner', 'LCA_outer', '#38bdf8'),
    ('Strut', 'strut_lower', 'strut_upper', COLORS['danger']),
    ('Tie Rod', 'tie_rod_inner', 'tie_rod_outer', COLORS['success']),
]
REAR_LINKS = [
    ('Trailing', 'trailing_arm_front_inner', 'trailing_arm_outer', COLORS['accent']),
    ('Upper', 'upper_arm_inner', 'upper_arm_outer', COLORS['danger']),
    ('Lwr Front', 'lower_front_arm_inner', 'lower_front_arm_outer', COLORS['success']),
    ('Lwr Rear', 'lower_rear_arm_inner', 'lower_rear_arm_outer', '#fb923c'),
]

def build_2d_views(hp, susp_type='front', kc_results=None, travel_idx=None):
    views = [('Rear (Y-Z)', 1, 2), ('Side (X-Z)', 0, 2), ('Top (X-Y)', 0, 1)]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[v[0] for v in views], horizontal_spacing=0.06)
    links = FRONT_LINKS if susp_type == 'front' else REAR_LINKS
    for col_i, (_, xi, yi) in enumerate(views, 1):
        _add_2d_links(fig, hp, xi, yi, 1, col_i, links, muted=True)
        if kc_results is not None and travel_idx is not None:
            r = kc_results[travel_idx]
            if r.error is None:
                if susp_type == 'front':
                    hp_m = dict(hp); hp_m['LCA_outer'] = r.lca_outer; hp_m['strut_lower'] = r.strut_lower; hp_m['tie_rod_outer'] = r.tie_rod_outer
                    _add_2d_links(fig, hp_m, xi, yi, 1, col_i, links, muted=False, wc_override=r.wheel_center)
                else:
                    hp_m = dict(hp); hp_m['trailing_arm_outer'] = r.trailing_arm_outer; hp_m['upper_arm_outer'] = r.upper_arm_outer
                    hp_m['lower_front_arm_outer'] = r.lower_front_arm_outer; hp_m['lower_rear_arm_outer'] = r.lower_rear_arm_outer
                    _add_2d_links(fig, hp_m, xi, yi, 1, col_i, links, muted=False, wc_override=r.wheel_center)
        fig.update_xaxes(title_text=['X','Y','Z'][xi]+' [mm]', row=1, col=col_i)
        fig.update_yaxes(title_text=['X','Y','Z'][yi]+' [mm]', row=1, col=col_i)
    return apply_plotly_theme(fig, 400)


def build_kc_plots(kc_data, title_prefix):
    ok = [x for x in kc_data if x.error is None]
    if not ok: return apply_plotly_theme(go.Figure())
    tr = [x.wheel_travel_mm for x in ok]
    metrics = {'Camber': ([x.camber_deg for x in ok], COLORS['accent']),
               'Toe': ([x.toe_deg for x in ok], COLORS['danger']),
               'Track Change': ([x.track_change_mm for x in ok], COLORS['success']),
               'Motion Ratio': ([x.motion_ratio for x in ok], '#fb923c')}
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f'{title_prefix} {k}' for k in metrics], vertical_spacing=0.16, horizontal_spacing=0.08)
    for (name, (vals, color)), (r, c) in zip(metrics.items(), [(1,1),(1,2),(2,1),(2,2)]):
        fig.add_trace(go.Scatter(x=tr, y=vals, mode='lines+markers', marker=dict(size=2), line=dict(color=color, width=2), name=name), r, c)
    for i in range(1,3):
        for j in range(1,3):
            fig.update_xaxes(title_text='Travel [mm]', row=i, col=j)
    return apply_plotly_theme(fig, 600)


# ══════════════════════════════════════════════
# RESULT PLOTS
# ══════════════════════════════════════════════

def build_compliance_plots(front_lat, rear_lat):
    fig = make_subplots(rows=1, cols=3, subplot_titles=['Lateral Defl', 'Camber Compl', 'Toe Compl'], horizontal_spacing=0.08)
    for data, name, color in [(front_lat, 'Front', COLORS['front']), (rear_lat, 'Rear', COLORS['rear'])]:
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.lateral_deflection_mm, name=name, line=dict(color=color, width=2)), 1, 1)
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.camber_compliance_deg, showlegend=False, line=dict(color=color, width=2)), 1, 2)
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.toe_compliance_deg, showlegend=False, line=dict(color=color, width=2)), 1, 3)
    for c in range(1,4): fig.update_xaxes(title_text='Force [N]', row=1, col=c)
    return apply_plotly_theme(fig, 380)

def build_effective_rates_plot(front_eff, rear_eff):
    cats = ['Wheel Rate', 'w/ Bush', 'Damp Comp', 'Damp Reb', 'Bush Red %']
    fv = [front_eff['effective_spring_rate_N_per_mm'], front_eff['effective_wheel_rate_with_bush_N_per_mm'],
          front_eff['effective_damping_comp_Ns_per_mm'], front_eff['effective_damping_reb_Ns_per_mm'], front_eff['bush_reduction_pct']]
    rv = [rear_eff['effective_spring_rate_N_per_mm'], rear_eff['effective_wheel_rate_with_bush_N_per_mm'],
          rear_eff['effective_damping_comp_Ns_per_mm'], rear_eff['effective_damping_reb_Ns_per_mm'], rear_eff['bush_reduction_pct']]
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Front', x=cats, y=fv, marker_color=COLORS['front']))
    fig.add_trace(go.Bar(name='Rear', x=cats, y=rv, marker_color=COLORS['rear']))
    fig.update_layout(barmode='group', yaxis_title='Value')
    return apply_plotly_theme(fig, 380)

def build_radar_plot(sub_scores):
    cats = list(sub_scores.keys()) + [list(sub_scores.keys())[0]]
    vals = list(sub_scores.values()) + [list(sub_scores.values())[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=cats, fill='toself',
        line=dict(color=COLORS['primary'], width=2), fillcolor='rgba(129,140,248,0.15)'))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0,10], gridcolor='rgba(99,102,241,0.15)'),
        angularaxis=dict(gridcolor='rgba(99,102,241,0.1)'), bgcolor='rgba(0,0,0,0)'))
    return apply_plotly_theme(fig, 350)

def build_time_domain_plot(sim, iso):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sim.time_s, y=sim.accel_cg_z, name='Raw', line=dict(color='rgba(96,165,250,0.4)', width=1)))
    fig.add_trace(go.Scatter(x=sim.time_s, y=iso.weighted_accel, name='Wk Weighted', line=dict(color=COLORS['primary'], width=1.5)))
    fig.update_layout(xaxis_title='Time [s]', yaxis_title='Accel [m/s²]')
    return apply_plotly_theme(fig, 360)

def build_psd_plot(iso):
    fig = go.Figure()
    if iso.freq_hz is not None:
        m = iso.freq_hz <= 80
        fig.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_unweighted[m], name='Unweighted', line=dict(color='rgba(96,165,250,0.4)', width=1.5)))
        fig.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_weighted[m], name='Weighted', line=dict(color=COLORS['primary'], width=2)))
    fig.update_layout(xaxis_title='Hz', yaxis_title='PSD', xaxis_type='log', yaxis_type='log')
    return apply_plotly_theme(fig, 360)

def build_band_energy_plot(iso):
    if not iso.band_rms: return apply_plotly_theme(go.Figure())
    bands = list(iso.band_rms.keys()); vals = list(iso.band_rms.values())
    colors = [COLORS['primary'], COLORS['accent'], COLORS['secondary'], COLORS['success'], COLORS['warning'], COLORS['danger']]
    fig = go.Figure(go.Bar(x=bands, y=vals, marker_color=colors[:len(bands)]))
    fig.update_layout(yaxis_title='Band RMS [m/s²]')
    return apply_plotly_theme(fig, 340)

def build_event_results(road, sim, iso):
    fig = make_subplots(rows=3, cols=2, subplot_titles=['Road Profile', 'CG Accel', 'Susp Deflection', 'Tire Deflection', 'Bounce', 'Pitch & Roll'],
        vertical_spacing=0.12, horizontal_spacing=0.08)
    t = sim.time_s
    fig.add_trace(go.Scatter(x=road.time_s, y=road.elevation_m*1000, name='Road', line=dict(color='#a16207', width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=sim.accel_cg_z, name='Raw', line=dict(color='rgba(96,165,250,0.4)', width=1)), 1, 2)
    fig.add_trace(go.Scatter(x=t, y=iso.weighted_accel, name='Wk', line=dict(color=COLORS['primary'], width=1.5)), 1, 2)
    if sim.susp_deflection is not None:
        fig.add_trace(go.Scatter(x=t, y=sim.susp_deflection[0]*1000, name='FL', line=dict(color=COLORS['front'], width=1.5)), 2, 1)
        fig.add_trace(go.Scatter(x=t, y=sim.susp_deflection[2]*1000, name='RL', line=dict(color=COLORS['rear'], width=1.5, dash='dash')), 2, 1)
    if sim.tire_deflection is not None:
        fig.add_trace(go.Scatter(x=t, y=sim.tire_deflection[0]*1000, name='FL', line=dict(color=COLORS['success'], width=1.5)), 2, 2)
        fig.add_trace(go.Scatter(x=t, y=sim.tire_deflection[2]*1000, name='RL', line=dict(color='#fb923c', width=1.5, dash='dash')), 2, 2)
    fig.add_trace(go.Scatter(x=t, y=sim.z_s*1000, name='Bounce', line=dict(color=COLORS['accent'], width=2)), 3, 1)
    fig.add_trace(go.Scatter(x=t, y=np.degrees(sim.theta), name='Pitch', line=dict(color=COLORS['danger'], width=2)), 3, 2)
    fig.add_trace(go.Scatter(x=t, y=np.degrees(sim.phi), name='Roll', line=dict(color=COLORS['success'], width=2)), 3, 2)
    for i in range(1,4):
        for j in range(1,3):
            fig.update_xaxes(title_text='Time [s]', row=i, col=j)
    return apply_plotly_theme(fig, 800)


# ══════════════════════════════════════════════
# HARDPOINT EDITOR
# ══════════════════════════════════════════════

def hardpoint_editor(hp_dict, key_prefix):
    rows = []
    for key, val in hp_dict.items():
        if isinstance(val, list) and len(val) == 3:
            rows.append({'Point': key, 'X': float(val[0]), 'Y': float(val[1]), 'Z': float(val[2])})
    df = pd.DataFrame(rows)
    csv_file = st.file_uploader(f"Upload CSV ({key_prefix})", type=['csv'], key=f"csv_{key_prefix}")
    if csv_file is not None:
        try:
            up = pd.read_csv(csv_file)
            for cols in [('Point','X (mm)','Y (mm)','Z (mm)'), ('Point','X','Y','Z')]:
                if all(c in up.columns for c in cols):
                    for _, row in up.iterrows():
                        mask = df['Point'] == row[cols[0]]
                        if mask.any():
                            df.loc[mask, 'X'] = row[cols[1]]; df.loc[mask, 'Y'] = row[cols[2]]; df.loc[mask, 'Z'] = row[cols[3]]
                    st.success(f"Loaded {len(up)} points"); break
        except Exception as e:
            st.error(f"CSV error: {e}")
    edited = st.data_editor(df, key=f"hp_{key_prefix}", use_container_width=True, hide_index=True,
        column_config={'Point': st.column_config.TextColumn('Point', disabled=True),
                       'X': st.column_config.NumberColumn('X [mm]', format="%.1f"),
                       'Y': st.column_config.NumberColumn('Y [mm]', format="%.1f"),
                       'Z': st.column_config.NumberColumn('Z [mm]', format="%.1f")})
    overrides = {}
    for _, row in edited.iterrows():
        orig = hp_dict[row['Point']]
        new_val = [row['X'], row['Y'], row['Z']]
        if new_val != [float(orig[0]), float(orig[1]), float(orig[2])]:
            overrides[row['Point']] = new_val
    return overrides


# ══════════════════════════════════════════════
# ANALYSIS ENGINE
# ══════════════════════════════════════════════

def run_analysis_pipeline(config_dir, road_class, speed_kmh, bush_f, bush_r, spring_f, spring_r,
                          front_hp_ov=None, rear_hp_ov=None, k_arb_f=0.0, k_arb_r=0.0,
                          total_mass_kg=None, front_unsprung_axle_kg=None, rear_unsprung_axle_kg=None,
                          progress_cb=None):
    import yaml
    from main import create_bushing_sets
    from vehicle.kinematics.macpherson import MacPhersonKinematics
    from vehicle.kinematics.multilink import MultiLinkKinematics
    from vehicle.compliance.compliance_test import ComplianceAnalyzer
    from vehicle.dynamics.full_car import FullCarRideModel
    from road.road_profile import generate_iso8608_road_fft
    from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer

    def _p(step, msg):
        if progress_cb: progress_cb(step/6, msg)

    _p(0, "Loading configuration...")
    with open(os.path.join(config_dir, 'front_macpherson.yaml')) as f: front_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'rear_multilink.yaml')) as f: rear_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'vehicle.yaml')) as f: veh_cfg = yaml.safe_load(f)

    if front_hp_ov:
        for k, v in front_hp_ov.items(): front_cfg['hardpoints'][k] = v
    if rear_hp_ov:
        for k, v in rear_hp_ov.items(): rear_cfg['hardpoints'][k] = v

    for label, cfg_key in {'LCA Front':'LCA_front','LCA Rear':'LCA_rear','Strut Upper':'strut_upper'}.items():
        if label in bush_f:
            front_cfg['bushings'][cfg_key]['k_radial_y'] = bush_f[label]
            front_cfg['bushings'][cfg_key]['k_radial_z'] = bush_f[label]
    for label, cfg_key in {'Trailing':'trailing_arm','Upper':'upper_arm','Lower Front':'lower_front_arm','Lower Rear':'lower_rear_arm'}.items():
        if label in bush_r:
            rear_cfg['bushings'][cfg_key]['k_radial_y'] = bush_r[label]
            rear_cfg['bushings'][cfg_key]['k_radial_z'] = bush_r[label]

    front_cfg['spring']['rate_N_per_mm'] = spring_f
    rear_cfg['spring']['rate_N_per_mm'] = spring_r
    if total_mass_kg: veh_cfg['vehicle']['total_mass_kg'] = float(total_mass_kg)
    if front_unsprung_axle_kg: veh_cfg['vehicle']['front_unsprung_mass_per_wheel_kg'] = float(front_unsprung_axle_kg) / 2.0
    if rear_unsprung_axle_kg: veh_cfg['vehicle']['rear_unsprung_mass_per_wheel_kg'] = float(rear_unsprung_axle_kg) / 2.0

    road_cfg = veh_cfg.setdefault('road', {})
    road_cfg['default_class'] = road_class; road_cfg['speed_kmh'] = speed_kmh

    _p(1, "K&C kinematic analysis...")
    front_kc = MacPhersonKinematics(front_cfg['hardpoints']).sweep_wheel_travel((-80, 80), steps=81)
    rear_kc = MultiLinkKinematics(rear_cfg['hardpoints']).sweep_wheel_travel((-80, 80), steps=81)
    front_static = next((r for r in front_kc if abs(r.wheel_travel_mm) < 0.5), front_kc[40])
    rear_static = next((r for r in rear_kc if abs(r.wheel_travel_mm) < 0.5), rear_kc[40])

    _p(2, "Compliance analysis...")
    fb, rb = create_bushing_sets(front_cfg, rear_cfg)
    fc = ComplianceAnalyzer(fb, front_cfg['hardpoints'], 'macpherson')
    rc = ComplianceAnalyzer(rb, rear_cfg['hardpoints'], 'multilink')
    fl = fc.run_lateral_force_test(); rl = rc.run_lateral_force_test()
    flo = fc.run_longitudinal_force_test(); rlo = rc.run_longitudinal_force_test()

    _p(3, "Effective parameters...")
    f_mr = front_static.motion_ratio if front_static.motion_ratio > 0 else 0.7
    r_mr = rear_static.motion_ratio if rear_static.motion_ratio > 0 else 0.65
    front_eff = fc.get_effective_rates(front_cfg['spring']['rate_N_per_mm'], front_cfg['damper']['compression_Ns_per_mm'], front_cfg['damper']['rebound_Ns_per_mm'], f_mr)
    rear_eff = rc.get_effective_rates(rear_cfg['spring']['rate_N_per_mm'], rear_cfg['damper']['compression_Ns_per_mm'], rear_cfg['damper']['rebound_Ns_per_mm'], r_mr)

    _p(4, "Ride simulation (7-DOF)...")
    sim_cfg = veh_cfg['simulation']
    dur = sim_cfg.get('duration_s', sim_cfg.get('default_duration_s', 10.0))
    dt = sim_cfg.get('dt_s', sim_cfg.get('default_dt_s', 0.001))
    road = generate_iso8608_road_fft(road_class=road_cfg.get('default_class', 'B'),
        velocity_kmh=road_cfg.get('speed_kmh', 80.0), duration_s=dur, dt_s=dt)
    wb = (veh_cfg['vehicle']['cg_to_front_axle_mm'] + veh_cfg['vehicle']['cg_to_rear_axle_mm']) / 1000.0
    v = road_cfg.get('speed_kmh', 80.0) / 3.6
    delay = int(wb / v / dt) if v > 0 else 0
    r4 = np.zeros((4, len(road.elevation_m)))
    r4[0] = r4[1] = road.elevation_m
    if delay > 0: r4[2, delay:] = road.elevation_m[:-delay]; r4[3, delay:] = road.elevation_m[:-delay]
    else: r4[2] = r4[3] = road.elevation_m

    model = FullCarRideModel.from_config(os.path.join(config_dir, 'vehicle.yaml'), front_eff, rear_eff,
        k_arb_f=k_arb_f, k_arb_r=k_arb_r,
        total_mass_kg=veh_cfg['vehicle'].get('total_mass_kg'),
        m_u_f=veh_cfg['vehicle'].get('front_unsprung_mass_per_wheel_kg'),
        m_u_r=veh_cfg['vehicle'].get('rear_unsprung_mass_per_wheel_kg'),
        damper_comp_f=front_cfg['damper'].get('fv_curve_comp'), damper_reb_f=front_cfg['damper'].get('fv_curve_reb'),
        damper_comp_r=rear_cfg['damper'].get('fv_curve_comp'), damper_reb_r=rear_cfg['damper'].get('fv_curve_reb'))
    sim = model.simulate(road_inputs=r4, time=road.time_s, method=sim_cfg.get('solver', 'RK45'))

    _p(5, "ISO 2631 evaluation...")
    ev = ISO2631Evaluator(fs=1.0/dt); sc = RideComfortScorer()
    iso = ev.evaluate(sim.accel_cg_z, weighting='Wk'); score = sc.score(iso)
    seat = ev.compute_seat_factor(sim.accel_seat_z, sim.accel_floor_z)
    _p(6, "Complete!")

    return {'config': {'front': front_cfg, 'rear': rear_cfg, 'vehicle': veh_cfg},
            'kc': {'front': front_kc, 'rear': rear_kc},
            'kc_static': {'front': front_static, 'rear': rear_static},
            'compliance': {'front_lateral': fl, 'rear_lateral': rl, 'front_longitudinal': flo, 'rear_longitudinal': rlo},
            'effective_rates': {'front': front_eff, 'rear': rear_eff},
            'road': road, 'simulation': sim, 'iso2631': iso, 'seat_factor': seat, 'score': score}


def run_event_sim(config_dir, front_eff, rear_eff, veh_cfg, event_type, evt_params):
    from road.road_profile import generate_bump, generate_speed_bump, generate_expansion_joint
    from vehicle.dynamics.full_car import FullCarRideModel
    from evaluation.iso2631 import ISO2631Evaluator
    sim_cfg = veh_cfg['simulation']; dt = sim_cfg.get('dt_s', sim_cfg.get('default_dt_s', 0.001))
    if event_type == 'Half-Sine Bump': road = generate_bump('half_sine', evt_params['height_mm'], evt_params['length_mm'], evt_params['speed_kmh'], dt)
    elif event_type == 'Pothole': road = generate_bump('pothole', evt_params['height_mm'], evt_params['length_mm'], evt_params['speed_kmh'], dt)
    elif event_type == 'Trapezoidal Bump': road = generate_bump('trapezoidal', evt_params['height_mm'], evt_params['length_mm'], evt_params['speed_kmh'], dt)
    elif event_type == 'Speed Bump': road = generate_speed_bump(evt_params['speed_kmh'], dt)
    elif event_type == 'Expansion Joint': road = generate_expansion_joint(evt_params['speed_kmh'], evt_params.get('gap_mm', 30), evt_params.get('step_mm', 10), dt)
    else: road = generate_bump('half_sine', 30, 300, 30, dt)
    wb = (veh_cfg['vehicle']['cg_to_front_axle_mm'] + veh_cfg['vehicle']['cg_to_rear_axle_mm']) / 1000.0
    v = evt_params['speed_kmh'] / 3.6; dl = int(wb/v/dt) if v>0 else 0
    r4 = np.zeros((4, len(road.elevation_m))); r4[0] = r4[1] = road.elevation_m
    if 0 < dl < len(road.elevation_m): r4[2, dl:] = road.elevation_m[:-dl]; r4[3, dl:] = road.elevation_m[:-dl]
    else: r4[2] = r4[3] = road.elevation_m
    m = FullCarRideModel.from_config(os.path.join(config_dir, 'vehicle.yaml'), front_eff, rear_eff)
    sim = m.simulate(road_inputs=r4, time=road.time_s)
    iso = ISO2631Evaluator(fs=1.0/dt).evaluate(sim.accel_cg_z, weighting='Wk')
    return road, sim, iso


# ══════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════

def main():
    config_dir = os.path.join(PROJECT_ROOT, 'config')

    st.markdown("""<div class="main-header">
        <h1>Ride Comfort Studio</h1>
        <div class="subtitle">MacPherson + Multi-Link 4-Arm | 7-DOF Full Car | ISO 2631 | Project Management</div>
    </div>""", unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### Simulation")
        road_class = st.selectbox("Road Class", ['A','B','C','D'], index=1, key="rc")
        speed_kmh = st.slider("Speed (km/h)", 20, 160, 80, 10, key="spd")
        st.markdown("---")
        st.markdown("### Project")
        project_name = st.text_input("Name", "My Vehicle", key="pn")
        cs, cl = st.columns(2)
        save_btn = cs.button("Save", type="primary", use_container_width=True, key="sv")
        load_btn = cl.button("Load", use_container_width=True, key="ld")
        projects = list_projects()
        sel_proj = None
        if projects:
            for p in projects[:3]:
                st.markdown(f'<div class="project-card"><div class="name">{p["name"]}</div><div class="meta">{p["modified"]}</div></div>', unsafe_allow_html=True)
            sel_proj = st.selectbox("Select", [p['name'] for p in projects], key="sp", label_visibility="collapsed")
            if load_btn and sel_proj:
                proj = next((p for p in projects if p['name'] == sel_proj), None)
                if proj:
                    try:
                        st.session_state['loaded_project'] = load_project(proj['path'])
                        st.success("Loaded!"); st.rerun()
                    except Exception as e: st.error(str(e))
        st.markdown("---")
        run_btn = st.button("Run Full Analysis", type="primary", use_container_width=True, key="run")

    # Load configs
    import yaml
    with open(os.path.join(config_dir, 'front_macpherson.yaml')) as f: dfcfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'rear_multilink.yaml')) as f: drcfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'vehicle.yaml')) as f: dvcfg = yaml.safe_load(f)
    vcfg = dvcfg.get('vehicle', {})

    if 'loaded_project' in st.session_state:
        lp = st.session_state.pop('loaded_project')
        for k, v in lp.get('vehicle', {}).items():
            if k in vcfg: vcfg[k] = v

    # Tabs
    tabs = st.tabs(["📊 Overview", "🚗 Vehicle & Parts", "🔩 Components", "📐 K&C",
                    "🗜 Compliance", "📈 Ride", "⚡ Dynamics", "🛞 Event R&H",
                    "📚 Theory", "🤖 Optimizer", "🛠 Workspace"])
    tab_ov, tab_veh, tab_comp, tab_kc, tab_compl, tab_ride, tab_dyn, tab_evt, tab_theory, tab_opt, tab_workspace = tabs

    # ── Vehicle & Parts ──
    with tab_veh:
        st.markdown('<div class="section-header">Vehicle Specifications</div>', unsafe_allow_html=True)
        vc1, vc2, vc3 = st.columns(3)
        with vc1:
            st.markdown("##### Dimensions")
            veh_name = st.text_input("Vehicle Name", vcfg.get('name', 'My Vehicle'), key="vn")
            wheelbase_mm = st.number_input("Wheelbase [mm]", 2000.0, 4000.0, float(vcfg.get('wheelbase_mm', 2647.0)), 10.0, key="wb")
            front_track_mm = st.number_input("Front Track [mm]", 1200.0, 2000.0, float(vcfg.get('front_track_mm', 1558.0)), 10.0, key="ft")
            rear_track_mm = st.number_input("Rear Track [mm]", 1200.0, 2000.0, float(vcfg.get('rear_track_mm', 1542.4)), 10.0, key="rt")
            cg_front = st.number_input("CG-Front [mm]", 500.0, 3000.0, float(vcfg.get('cg_to_front_axle_mm', 1111.7)), 10.0, key="cgf")
            cg_rear = st.number_input("CG-Rear [mm]", 500.0, 3000.0, float(vcfg.get('cg_to_rear_axle_mm', 1535.3)), 10.0, key="cgr")
            cg_height = st.number_input("CG Height [mm]", 300.0, 1000.0, float(vcfg.get('cg_height_mm', 550.0)), 10.0, key="cgh")
        with vc2:
            st.markdown("##### Mass")
            front_sprung_kg = st.number_input("Front Sprung [kg]", 200.0, 2000.0, float(vcfg.get('front_sprung_mass_kg', 700.0)), 10.0, key="fsm")
            rear_sprung_kg = st.number_input("Rear Sprung [kg]", 200.0, 2000.0, float(vcfg.get('rear_sprung_mass_kg', 700.0)), 10.0, key="rsm")
            front_unsprung_axle_kg = st.number_input("Front Unsprung/Axle [kg]", 20.0, 400.0, float(vcfg.get('front_unsprung_mass_per_wheel_kg', 42.0))*2, 5.0, key="fum")
            rear_unsprung_axle_kg = st.number_input("Rear Unsprung/Axle [kg]", 20.0, 400.0, float(vcfg.get('rear_unsprung_mass_per_wheel_kg', 45.0))*2, 5.0, key="rum")
            passenger_kg = st.number_input("Passenger [kg]", 0.0, 300.0, float(vcfg.get('passenger_mass_kg', 75.0)), 5.0, key="pm")
            total_mass_kg = front_sprung_kg + rear_sprung_kg + front_unsprung_axle_kg + rear_unsprung_axle_kg + passenger_kg
            wd = (front_sprung_kg + front_unsprung_axle_kg) / total_mass_kg * 100
            st.markdown(f'<div class="glass-card"><h3>Total: {total_mass_kg:.0f} kg</h3><p>F/R: {wd:.1f}% / {100-wd:.1f}%</p></div>', unsafe_allow_html=True)
            ixx = st.number_input("Ixx [kg*m2]", 100.0, 5000.0, float(vcfg.get('Ixx_roll_kg_m2', 600.0)), 50.0, key="ixx")
            iyy = st.number_input("Iyy [kg*m2]", 500.0, 10000.0, float(vcfg.get('Iyy_pitch_kg_m2', 2800.0)), 50.0, key="iyy")
        with vc3:
            st.markdown("##### Tires")
            ft_radius = st.number_input("FR Radius [mm]", 250.0, 500.0, float(vcfg.get('front_tire_radius_mm', 330.5)), 1.0, key="ftr")
            ft_stiff = st.number_input("FR Stiffness [N/mm]", 100.0, 10000.0, float(vcfg.get('front_tire_stiffness_N_per_mm', 5660.5)), 50.0, key="ftk")
            rt_radius = st.number_input("RR Radius [mm]", 250.0, 500.0, float(vcfg.get('rear_tire_radius_mm', 335.9)), 1.0, key="rtr")
            rt_stiff = st.number_input("RR Stiffness [N/mm]", 100.0, 10000.0, float(vcfg.get('rear_tire_stiffness_N_per_mm', 5247.5)), 50.0, key="rtk")

        st.markdown('<div class="section-header">Hardpoints</div>', unsafe_allow_html=True)
        hp1, hp2 = st.columns(2)
        with hp1:
            st.markdown("**Front MacPherson**")
            front_hp_ov = hardpoint_editor(dfcfg['hardpoints'], 'front')
        with hp2:
            st.markdown("**Rear Multi-Link**")
            rear_hp_ov = hardpoint_editor(drcfg['hardpoints'], 'rear')

    # ── Components ──
    with tab_comp:
        st.markdown('<div class="section-header">Component Characteristics</div>', unsafe_allow_html=True)
        csub = st.tabs(["Spring", "Damper", "Bushing", "ARB"])
        with csub[0]:
            c1, c2 = st.columns(2)
            fsc = dfcfg.get('spring', {}); rsc = drcfg.get('spring', {})
            with c1:
                st.markdown("##### Front Spring")
                f_rate = st.number_input("Rate [N/mm]", 10.0, 80.0, float(fsc.get('rate_N_per_mm', 28.0)), 1.0, key="fr")
                f_bs = st.number_input("BS Gap [mm]", 10.0, 100.0, 60.0, 5.0, key="fbs")
                f_bsr = st.number_input("BS Rate [N/mm]", 50.0, 500.0, 150.0, 10.0, key="fbsr")
                f_rg = st.number_input("RS Gap [mm]", 10.0, 100.0, 70.0, 5.0, key="frg")
                f_rr = st.number_input("RS Rate [N/mm]", 50.0, 500.0, 200.0, 10.0, key="frr")
                fl = float(fsc.get('free_height_mm', 350.0)); fd = float(fsc.get('design_height_mm', fl-30))
                st.plotly_chart(build_spring_ld_curve(f_rate, fl, max(0,fl-fd), f_bs, f_bsr, f_rg, f_rr), use_container_width=True, key="sf")
            with c2:
                st.markdown("##### Rear Spring")
                r_rate = st.number_input("Rate [N/mm]", 10.0, 80.0, float(rsc.get('rate_N_per_mm', 32.0)), 1.0, key="rr")
                r_bs = st.number_input("BS Gap [mm]", 10.0, 100.0, 60.0, 5.0, key="rbs")
                r_bsr = st.number_input("BS Rate [N/mm]", 50.0, 500.0, 150.0, 10.0, key="rbsr")
                r_rg = st.number_input("RS Gap [mm]", 10.0, 100.0, 70.0, 5.0, key="rrg")
                r_rr = st.number_input("RS Rate [N/mm]", 50.0, 500.0, 200.0, 10.0, key="rrr")
                rl = float(rsc.get('free_height_mm', 320.0)); rd = float(rsc.get('design_height_mm', rl-25))
                st.plotly_chart(build_spring_ld_curve(r_rate, rl, max(0,rl-rd), r_bs, r_bsr, r_rg, r_rr), use_container_width=True, key="sr")
            spring_f = f_rate; spring_r = r_rate

        with csub[1]:
            d1, d2 = st.columns(2)
            fdc = dfcfg.get('damper', {}); rdc = drcfg.get('damper', {})
            with d1:
                st.markdown("##### Front Damper")
                fc_c = st.number_input("Comp [Ns/mm]", 0.5, 5.0, float(fdc.get('compression_Ns_per_mm', 1.5)), 0.1, key="fdc")
                fr_c = st.number_input("Reb [Ns/mm]", 1.0, 10.0, float(fdc.get('rebound_Ns_per_mm', 4.0)), 0.1, key="fdr")
                fb_v = st.number_input("Blow-off [mm/s]", 50.0, 500.0, 200.0, 10.0, key="fbv")
                st.plotly_chart(build_damper_force_curve(fc_c, fr_c, fb_v, 0.4, fdc.get('fv_curve_comp'), fdc.get('fv_curve_reb')), use_container_width=True, key="df")
            with d2:
                st.markdown("##### Rear Damper")
                rc_c = st.number_input("Comp [Ns/mm]", 0.5, 5.0, float(rdc.get('compression_Ns_per_mm', 1.8)), 0.1, key="rdc")
                rr_c = st.number_input("Reb [Ns/mm]", 1.0, 10.0, float(rdc.get('rebound_Ns_per_mm', 4.5)), 0.1, key="rdr")
                rb_v = st.number_input("Blow-off [mm/s]", 50.0, 500.0, 180.0, 10.0, key="rbv")
                st.plotly_chart(build_damper_force_curve(rc_c, rr_c, rb_v, 0.4, rdc.get('fv_curve_comp'), rdc.get('fv_curve_reb')), use_container_width=True, key="dr")

        with csub[2]:
            bsel = st.selectbox("Bushing", ['Front LCA_front','Front LCA_rear','Front strut_upper',
                'Rear trailing_arm','Rear upper_arm','Rear lower_front_arm','Rear lower_rear_arm'], key="bs")
            bc = dfcfg['bushings'][bsel.split(' ')[1]] if bsel.startswith('Front') else drcfg['bushings'][bsel.split(' ')[1]]
            b1, b2 = st.columns([1, 3])
            with b1:
                bax = st.number_input("k_ax [N/mm]", 50.0, 20000.0, float(bc['k_axial']), 10.0, key="bax")
                bry = st.number_input("k_rY [N/mm]", 100.0, 60000.0, float(bc['k_radial_y']), 50.0, key="bry")
                brz = st.number_input("k_rZ [N/mm]", 100.0, 30000.0, float(bc['k_radial_z']), 50.0, key="brz")
                bhd = st.number_input("Onset [mm]", 1.0, 15.0, float(bc.get('hardening_disp_mm', 5.0)), 0.5, key="bhd")
                bhf = st.number_input("Factor", 1.0, 10.0, float(bc.get('hardening_factor', 3.0)), 0.5, key="bhf")
            with b2:
                st.plotly_chart(build_bushing_stiffness_curve(bax, bry, brz, bhd, bhf), use_container_width=True, key="bc")

            st.markdown("##### Analysis Bushings")
            bush_f = {}; bfc = st.columns(3)
            for i, (nm, bd) in enumerate({'LCA Front': dfcfg['bushings']['LCA_front'], 'LCA Rear': dfcfg['bushings']['LCA_rear'], 'Strut Upper': dfcfg['bushings']['strut_upper']}.items()):
                dv = float(bd.get('k_radial_y', 500.0))
                with bfc[i]: bush_f[nm] = st.number_input(f"FR {nm}", 100.0, max(2000.0, dv*1.2), dv, 50.0, key=f"bf{i}")
            bush_r = {}; brc = st.columns(4)
            for i, (nm, bd) in enumerate({'Trailing': drcfg['bushings']['trailing_arm'], 'Upper': drcfg['bushings']['upper_arm'],
                    'Lower Front': drcfg['bushings']['lower_front_arm'], 'Lower Rear': drcfg['bushings']['lower_rear_arm']}.items()):
                dv = float(bd.get('k_radial_y', 500.0))
                with brc[i]: bush_r[nm] = st.number_input(f"RR {nm}", 100.0, max(2000.0, dv*1.2), dv, 50.0, key=f"br{i}")

        with csub[3]:
            a1, a2 = st.columns(2)
            af = max(0.0, min(200.0, float(dfcfg.get('stabilizer', {}).get('rate_N_per_mm', 0.0))))
            ar = max(0.0, min(200.0, float(drcfg.get('stabilizer', {}).get('rate_N_per_mm', 0.0))))
            with a1:
                st.markdown("##### Front ARB")
                k_arb_f = st.number_input("Rate [N/mm]", 0.0, 200.0, af, 5.0, key="af")
                st.plotly_chart(build_arb_curve(k_arb_f), use_container_width=True, key="afc")
            with a2:
                st.markdown("##### Rear ARB")
                k_arb_r = st.number_input("Rate [N/mm]", 0.0, 200.0, ar, 5.0, key="ar")
                st.plotly_chart(build_arb_curve(k_arb_r), use_container_width=True, key="arc")

    # ── Save project ──
    if save_btn:
        try:
            pd_data = build_project_data(project_name, f"{veh_name}",
                {'name': veh_name, 'total_mass_kg': total_mass_kg, 'wheelbase_mm': wheelbase_mm,
                 'front_track_mm': front_track_mm, 'rear_track_mm': rear_track_mm,
                 'cg_to_front_axle_mm': cg_front, 'cg_to_rear_axle_mm': cg_rear,
                 'front_sprung_mass_kg': front_sprung_kg, 'rear_sprung_mass_kg': rear_sprung_kg,
                 'front_unsprung_mass_per_wheel_kg': front_unsprung_axle_kg/2,
                 'rear_unsprung_mass_per_wheel_kg': rear_unsprung_axle_kg/2,
                 'passenger_mass_kg': passenger_kg},
                {'spring_rate': spring_f, 'arb': k_arb_f},
                {'spring_rate': spring_r, 'arb': k_arb_r},
                {'road_class': road_class, 'speed_kmh': speed_kmh})
            save_project(pd_data)
            st.sidebar.success("Saved!")
        except Exception as e:
            st.sidebar.error(str(e))

    # ── Run Analysis ──
    if run_btn or 'results' not in st.session_state:
        pb = st.progress(0, text="Initializing...")
        try:
            import yaml
            with open(os.path.join(config_dir, 'vehicle.yaml')) as f: _vc = yaml.safe_load(f)
            tf = _vc['vehicle']['front_track_mm'] / 2000.0
            tr = _vc['vehicle']['rear_track_mm'] / 2000.0
            kaf = float(k_arb_f) * 1000.0 * (2*tf)**2
            kar = float(k_arb_r) * 1000.0 * (2*tr)**2
            _vc['vehicle'].update({'total_mass_kg': total_mass_kg,
                'front_unsprung_mass_per_wheel_kg': front_unsprung_axle_kg/2,
                'rear_unsprung_mass_per_wheel_kg': rear_unsprung_axle_kg/2,
                'front_sprung_mass_kg': front_sprung_kg, 'rear_sprung_mass_kg': rear_sprung_kg,
                'passenger_mass_kg': passenger_kg, 'k_arb_f_Nm_per_rad': kaf, 'k_arb_r_Nm_per_rad': kar})
            with open(os.path.join(config_dir, 'vehicle.yaml'), 'w') as f:
                yaml.safe_dump(_vc, f, default_flow_style=False, allow_unicode=True)

            results = run_analysis_pipeline(config_dir, road_class, speed_kmh, bush_f, bush_r, spring_f, spring_r,
                front_hp_ov, rear_hp_ov, kaf, kar, total_mass_kg, front_unsprung_axle_kg, rear_unsprung_axle_kg,
                progress_cb=lambda p, m: pb.progress(min(p, 1.0), text=m))
            st.session_state['results'] = results
            # sidebar_params 저장 (Optimizer 탭에서 사용)
            st.session_state['sidebar_params'] = {
                'f_spring_rate': spring_f, 'r_spring_rate': spring_r,
                'f_damp_comp': fc_c, 'f_damp_reb': fr_c,
                'r_damp_comp': rc_c, 'r_damp_reb': rr_c,
                'f_bush_lca_front':   bush_f.get('LCA Front',   800.0),
                'f_bush_lca_rear':    bush_f.get('LCA Rear',    800.0),
                'f_bush_strut_upper': bush_f.get('Strut Upper', 800.0),
                'r_bush_trailing':    bush_r.get('Trailing',    800.0),
                'r_bush_upper_arm':   bush_r.get('Upper',       800.0),
                'r_bush_lower_front': bush_r.get('Lower Front', 800.0),
                'r_bush_lower_rear':  bush_r.get('Lower Rear',  800.0),
                'k_arb_f': k_arb_f, 'k_arb_r': k_arb_r,
                'road_class': road_class, 'velocity_kmh': speed_kmh,
            }
            pb.empty()
        except Exception as e:
            pb.empty()
            st.error(f"Analysis failed: {e}")
            import traceback; st.code(traceback.format_exc())
            return

    if 'results' not in st.session_state:
        with tab_ov: st.info("Click **Run Full Analysis** in the sidebar.")
        return

    R = st.session_state['results']
    s = R['score']; iso = R['iso2631']
    veh = R['config']['vehicle']['vehicle']
    feff = R['effective_rates']['front']; reff = R['effective_rates']['rear']

    # Compute natural frequencies
    m_s = veh['total_mass_kg'] - (veh.get('front_unsprung_mass_per_wheel_kg',42)*2 + veh.get('rear_unsprung_mass_per_wheel_kg',45)*2)
    a_d = veh['cg_to_front_axle_mm']/1000; b_d = veh['cg_to_rear_axle_mm']/1000; L_wb = a_d+b_d
    k_sf = feff['effective_wheel_rate_with_bush_N_per_mm']*1000; k_sr = reff['effective_wheel_rate_with_bush_N_per_mm']*1000
    m_sf = m_s*b_d/L_wb/2; m_sr = m_s*a_d/L_wb/2
    fn_f = np.sqrt(k_sf/m_sf)/(2*np.pi); fn_r = np.sqrt(k_sr/m_sr)/(2*np.pi)

    # ── Overview ──
    with tab_ov:
        gc = grade_color(s['total_score'])

        # 한계 안내 배너
        st.markdown("""
        <div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.3);
                    border-radius:8px;padding:10px 16px;margin-bottom:16px;font-size:0.82rem;
                    color:#fcd34d;display:flex;align-items:center;gap:10px">
          <span style="font-size:1.1rem">⚠️</span>
          <span>
            <strong>계산 한계 안내:</strong> 이 결과는 7-DOF 선형 강성 모델 + 정적 K&C 기반입니다.
            실차 대비 ±15-25% 오차 존재. 상세 한계는 <strong>📚 Theory</strong> 탭 하단을 참조하세요.
          </span>
        </div>
        """, unsafe_allow_html=True)

        h1, h2, h3 = st.columns([1,1,1])
        with h1:
            score_v = s['total_score']
            bar_pct = int(score_v / 10 * 100)
            st.markdown(f"""
            <div class="glass-card score-display">
              <div class="score-number" style="color:{gc};font-size:4rem">{score_v:.2f}</div>
              <div class="score-label">Comfort Score / 10</div>
              <div style="background:rgba(255,255,255,0.06);border-radius:6px;
                          height:8px;margin:10px 0;overflow:hidden">
                <div style="background:{gc};width:{bar_pct}%;height:100%;
                            border-radius:6px;transition:width 0.5s"></div>
              </div>
              <div class="grade-badge" style="background:{gc}22;color:{gc};
                           border:1px solid {gc}55;font-size:1rem;padding:4px 16px">
                Grade {s["grade"]} — {iso.comfort_level}
              </div>
            </div>
            """, unsafe_allow_html=True)
        with h2:
            def _metric_color(val, good_max, warn_max):
                if val <= good_max: return '#10b981'
                if val <= warn_max: return '#f59e0b'
                return '#ef4444'
            rms_c  = _metric_color(iso.rms, 0.25, 0.5)
            vdv_c  = _metric_color(iso.vdv, 8.5, 17.0)
            crest_c = _metric_color(iso.crest_factor, 6, 9)
            seat_v = R.get('seat_factor', {}).get('seat_factor', 1.0)
            seat_c = _metric_color(seat_v, 1.1, 1.3)
            st.markdown(f"""
            <div class="glass-card"><h3>ISO 2631 Metrics</h3>
              <div class="metric-row">
                <div class="metric-card">
                  <div class="value" style="color:{rms_c}">{iso.rms:.4f}</div>
                  <div class="label">Wk RMS [m/s²]</div>
                  <div style="font-size:0.68rem;color:#64748b">≤0.25 good</div>
                </div>
                <div class="metric-card">
                  <div class="value" style="color:{vdv_c}">{iso.vdv:.3f}</div>
                  <div class="label">VDV [m/s^1.75]</div>
                  <div style="font-size:0.68rem;color:#64748b">≤8.5 good</div>
                </div>
              </div>
              <div class="metric-row">
                <div class="metric-card">
                  <div class="value" style="color:{crest_c}">{iso.crest_factor:.2f}</div>
                  <div class="label">Crest Factor</div>
                  <div style="font-size:0.68rem;color:#64748b">≤6 good</div>
                </div>
                <div class="metric-card">
                  <div class="value" style="color:{seat_c}">{seat_v:.3f}</div>
                  <div class="label">SEAT Factor</div>
                  <div style="font-size:0.68rem;color:#64748b">≤1.1 good</div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        with h3:
            fn_target_ok_f = '✅' if 0.9 <= fn_f <= 1.6 else '⚠️'
            fn_target_ok_r = '✅' if 0.9 <= fn_r <= 1.6 else '⚠️'
            st.markdown(f"""
            <div class="glass-card"><h3>System Dynamics</h3>
              <div class="metric-row">
                <div class="metric-card">
                  <div class="value" style="color:{COLORS['front']}">{fn_f:.2f} Hz</div>
                  <div class="label">Front fn {fn_target_ok_f}</div>
                </div>
                <div class="metric-card">
                  <div class="value" style="color:{COLORS['rear']}">{fn_r:.2f} Hz</div>
                  <div class="label">Rear fn {fn_target_ok_r}</div>
                </div>
              </div>
              <div style="color:#64748b;font-size:0.72rem;margin-top:4px">
                타겟: 1.0~1.5 Hz (승용차 기준)<br>
                Front Rate: {feff['effective_wheel_rate_with_bush_N_per_mm']:.1f} N/mm &nbsp;|&nbsp;
                Rear: {reff['effective_wheel_rate_with_bush_N_per_mm']:.1f} N/mm
              </div>
            </div>
            """, unsafe_allow_html=True)

        o1, o2 = st.columns(2)
        with o1: st.plotly_chart(build_radar_plot(s['sub_scores']), use_container_width=True, key="orad")
        with o2:
            f_ok = sum(1 for x in R['kc']['front'] if x.error is None)
            r_ok = sum(1 for x in R['kc']['rear'] if x.error is None)
            st.markdown(f'<div class="glass-card"><div class="metric-row">'
                f'<div class="metric-card"><div class="value" style="color:{COLORS["front"]};">{f_ok}/81</div><div class="label">FR Converged</div></div>'
                f'<div class="metric-card"><div class="value" style="color:{COLORS["rear"]};">{r_ok}/81</div><div class="label">RR Converged</div></div></div>'
                f'<div class="metric-row"><div class="metric-card"><div class="value">{feff["effective_wheel_rate_with_bush_N_per_mm"]:.1f}</div><div class="label">FR Rate [N/mm]</div></div>'
                f'<div class="metric-card"><div class="value">{reff["effective_wheel_rate_with_bush_N_per_mm"]:.1f}</div><div class="label">RR Rate [N/mm]</div></div></div></div>', unsafe_allow_html=True)

    # ── K&C ──
    with tab_kc:
        st.markdown('<div class="section-header">Kinematic Analysis</div>', unsafe_allow_html=True)
        kf, kr = st.columns(2)
        with kf: st.plotly_chart(build_kc_plots(R['kc']['front'], 'Front'), use_container_width=True, key="kcf")
        with kr: st.plotly_chart(build_kc_plots(R['kc']['rear'], 'Rear'), use_container_width=True, key="kcr")
        ts = st.slider("Wheel Travel", 0, 80, 40, 1, key="ts")
        gf, gr = st.columns(2)
        with gf: st.plotly_chart(build_2d_views(R['config']['front']['hardpoints'], 'front', R['kc']['front'], ts), use_container_width=True, key="2f")
        with gr: st.plotly_chart(build_2d_views(R['config']['rear']['hardpoints'], 'rear', R['kc']['rear'], ts), use_container_width=True, key="2r")

    # ── Compliance ──
    with tab_compl:
        st.plotly_chart(build_compliance_plots(R['compliance']['front_lateral'], R['compliance']['rear_lateral']), use_container_width=True, key="cl")
        st.plotly_chart(build_effective_rates_plot(feff, reff), use_container_width=True, key="er")

    # ── Ride ──
    with tab_ride:
        st.markdown('<div class="section-header">ISO 2631 Results</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score", f"{s['total_score']}/10"); m2.metric("RMS", f"{iso.rms:.4f}"); m3.metric("Grade", s['grade']); m4.metric("SEAT", f"{R['seat_factor']['seat_factor']:.3f}")
        ct, cp = st.columns(2)
        with ct: st.plotly_chart(build_time_domain_plot(R['simulation'], iso), use_container_width=True, key="td")
        with cp: st.plotly_chart(build_psd_plot(iso), use_container_width=True, key="ps")
        st.plotly_chart(build_band_energy_plot(iso), use_container_width=True, key="be")

    # ── Dynamics (Transmissibility) ──
    with tab_dyn:
        st.markdown('<div class="section-header">Transmissibility</div>', unsafe_allow_html=True)
        st.caption("Quarter-car frequency response (ref: nrsyed/half-car)")
        st.plotly_chart(build_transmissibility_plot(R), use_container_width=True, key="tr")
        c_sf = (feff['effective_damping_comp_Ns_per_mm']+feff['effective_damping_reb_Ns_per_mm'])/2*1000
        c_sr = (reff['effective_damping_comp_Ns_per_mm']+reff['effective_damping_reb_Ns_per_mm'])/2*1000
        zf = c_sf/(2*np.sqrt(k_sf*m_sf)); zr = c_sr/(2*np.sqrt(k_sr*m_sr))
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(f'<div class="glass-card"><h3>Front</h3>'
                f'<div class="metric-row"><div class="metric-card"><div class="value" style="color:{COLORS["front"]};">{fn_f:.2f}</div><div class="label">Ride [Hz]</div></div>'
                f'<div class="metric-card"><div class="value" style="color:{COLORS["front"]};">{zf:.3f}</div><div class="label">Damping Ratio</div></div></div></div>', unsafe_allow_html=True)
        with d2:
            st.markdown(f'<div class="glass-card"><h3>Rear</h3>'
                f'<div class="metric-row"><div class="metric-card"><div class="value" style="color:{COLORS["rear"]};">{fn_r:.2f}</div><div class="label">Ride [Hz]</div></div>'
                f'<div class="metric-card"><div class="value" style="color:{COLORS["rear"]};">{zr:.3f}</div><div class="label">Damping Ratio</div></div></div></div>', unsafe_allow_html=True)

    # ── Event R&H ──
    with tab_evt:
        st.markdown('<div class="section-header">Event Simulation</div>', unsafe_allow_html=True)
        e1, e2 = st.columns([1,3])
        with e1:
            et = st.selectbox("Event", ['Half-Sine Bump','Pothole','Trapezoidal Bump','Speed Bump','Expansion Joint'], key="et")
            es = st.number_input("Speed [km/h]", 5.0, 120.0, 30.0, 5.0, key="es")
            eh = st.number_input("Height [mm]", 5.0, 100.0, 30.0, 5.0, key="eh")
            el = st.number_input("Length [mm]", 50.0, 5000.0, 300.0, 50.0, key="el")
            ep = {'speed_kmh': es, 'height_mm': eh, 'length_mm': el}
            if et == 'Expansion Joint':
                ep['gap_mm'] = st.number_input("Gap [mm]", 5.0, 100.0, 30.0, 5.0, key="eg")
                ep['step_mm'] = st.number_input("Step [mm]", 1.0, 50.0, 10.0, 1.0, key="est")
            re = st.button("Run Event", type="primary", key="re")
        with e2:
            if re:
                with st.spinner("Running..."):
                    try:
                        er, esim, eiso = run_event_sim(config_dir, feff, reff, R['config']['vehicle'], et, ep)
                        st.session_state['evt'] = (er, esim, eiso)
                    except Exception as ex: st.error(str(ex))
            if 'evt' in st.session_state:
                er, esim, eiso = st.session_state['evt']
                em1, em2, em3, em4 = st.columns(4)
                em1.metric("Peak", f"{eiso.peak:.3f}"); em2.metric("RMS", f"{eiso.rms:.4f}"); em3.metric("VDV", f"{eiso.vdv:.4f}"); em4.metric("Crest", f"{eiso.crest_factor:.2f}")
                st.plotly_chart(build_event_results(er, esim, eiso), use_container_width=True, key="ep")
            else:
                st.info("Configure and click 'Run Event'.")

    # ── Theory & Verification ──
    with tab_theory:
        render_theory_page(R)

    # ── ML Optimizer ──
    with tab_opt:
        _sp = st.session_state.get('sidebar_params', {})
        render_optimizer_tab(R, _sp, config_dir=config_dir)

    with tab_workspace:
        render_custom_workspace(R)


def run_dashboard(config_dir='config'):
    main()

if __name__ == '__main__':
    main()
