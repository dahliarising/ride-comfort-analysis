"""
Streamlit 기반 승차감 분석 대시보드 (v2)

Features:
- Component input: Spring LD curve, Damper force curve, Bushing stiffness curves, ARB
- Hardpoint editor with CSV upload
- K&C results with 2D multi-view (front/side/top) + 3D viewer
- Component length/angle requirements from kinematic analysis
- K&C comparison: before vs after compliance
- Event road simulation (bump, pothole, speed bump, expansion joint) + R&H results

실행:
    streamlit run ui/dashboard.py
"""

import os
import sys
import io
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Ride Comfort Analyzer",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════
# COMPONENT CURVE BUILDERS
# ══════════════════════════════════════════════

def build_dataflow_graph():
    labels = [
        "CSV/YAML",
        "Components",
        "K&C",
        "Compliance",
        "Effective Rates",
        "Road Input",
        "Full-Car ODE",
        "ISO 2631",
        "Ride Score",
    ]
    idx = {k: i for i, k in enumerate(labels)}
    sources = [
        idx[labels[0]], idx[labels[1]], idx[labels[1]],
        idx[labels[2]], idx[labels[3]],
        idx[labels[5]], idx[labels[4]],
        idx[labels[6]], idx[labels[7]],
    ]
    targets = [
        idx[labels[1]], idx[labels[2]], idx[labels[3]],
        idx[labels[4]], idx[labels[4]],
        idx[labels[6]], idx[labels[6]],
        idx[labels[7]], idx[labels[8]],
    ]
    values = [1] * len(sources)

    fig = go.Figure(
        data=[go.Sankey(
            node=dict(
                pad=30, thickness=22,
                line=dict(color="#4f46e5", width=1),
                label=labels,
                color="#eef2ff",
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color="rgba(79,70,229,0.25)",
            ),
        )]
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
        font=dict(size=12.1))
    return fig


def build_component_flow_graph(component: str):
    component = component.lower()
    if component == "spring":
        labels = [
            "Spring specs",
            "Motion Ratio",
            "Wheel Rate",
            "Eff. Wheel Rate",
            "Full-Car ODE",
            "ISO 2631",
        ]
        links = [
            (0, 2), (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
        ]
    elif component == "damper":
        labels = [
            "Damper specs",
            "Motion Ratio",
            "Eff. Damping",
            "Full-Car ODE",
            "ISO 2631",
        ]
        links = [
            (0, 2), (1, 2),
            (2, 3),
            (3, 4),
        ]
    elif component == "bushing":
        labels = [
            "Bushing stiffness",
            "Compliance",
            "Effective Rates",
            "Full-Car ODE",
            "ISO 2631",
        ]
        links = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
        ]
    else:
        labels = ["Component", "Full-Car ODE", "Ride Metrics"]
        links = [(0, 1), (1, 2)]

    sources = [s for s, _ in links]
    targets = [t for _, t in links]
    values = [1] * len(links)
    fig = go.Figure(
        data=[go.Sankey(
            node=dict(
                pad=18, thickness=20,
                line=dict(color="#4f46e5", width=1),
                label=labels,
                color="#e0f2fe",
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color="rgba(59,130,246,0.25)",
            ),
        )]
    )
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
        font=dict(size=12.1))
    return fig

def build_spring_ld_curve(rate, free_len, preload, bs_gap, bs_rate, reb_gap, reb_rate):
    """Spring Load-Deflection curve with bump/rebound stops"""
    from vehicle.components.spring_damper import SpringModel
    spring = SpringModel(
        rate_N_per_mm=rate, free_length_mm=free_len, preload_mm=preload,
        bumpstop_gap_mm=bs_gap, bumpstop_rate_N_per_mm=bs_rate,
        rebound_stop_gap_mm=reb_gap, rebound_stop_rate_N_per_mm=reb_rate,
    )
    comp = np.linspace(-reb_gap - 20, bs_gap + 30, 300)
    force = np.array([spring.force(c) for c in comp])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=comp, y=force, mode='lines', line=dict(color='#2563eb', width=2.5),
        name='Spring Force', hovertemplate="Compression: %{x:.1f} mm<br>Force: %{y:.0f} N<extra></extra>"))
    # Mark bump stop
    fig.add_vline(x=bs_gap, line_dash="dash", line_color="red", annotation_text="Bump Stop")
    fig.add_vline(x=-reb_gap, line_dash="dash", line_color="orange", annotation_text="Reb Stop")
    fig.update_layout(xaxis_title='Compression [mm]', yaxis_title='Force [N]',
        height=350, margin=dict(l=60, r=20, t=30, b=40), title='Spring L-D Curve')
    return fig


def build_damper_force_curve(comp_c, reb_c, blowoff_v, blowoff_ratio, fv_comp=None, fv_reb=None):
    """Damper Force-Velocity curve with blow-off (optional CSV curves)"""
    from vehicle.components.spring_damper import DamperModel
    damper = DamperModel(
        compression_Ns_per_mm=comp_c, rebound_Ns_per_mm=reb_c,
        blowoff_velocity_mm_s=blowoff_v, blowoff_ratio=blowoff_ratio,
    )
    vel = np.linspace(-400, 400, 500)
    force = np.array([damper.force(v) for v in vel])

    fig = go.Figure()
    has_csv = bool(fv_comp) or bool(fv_reb)
    dash = 'dash' if has_csv else None

    # CSV curves (m/s -> mm/s)
    if fv_comp:
        v_c = [v * 1000.0 for v, _ in fv_comp]
        f_c = [f for _, f in fv_comp]
        fig.add_trace(go.Scatter(x=v_c, y=f_c, mode='lines+markers',
            line=dict(color='#dc2626', width=2.5), marker=dict(size=5),
            name='Compression (CSV)',
            hovertemplate="Vel: %{x:.1f} mm/s<br>Force: %{y:.0f} N<extra>CSV</extra>"))
    if fv_reb:
        v_r = [-v * 1000.0 for v, _ in fv_reb]
        f_r = [-f for _, f in fv_reb]
        fig.add_trace(go.Scatter(x=v_r, y=f_r, mode='lines+markers',
            line=dict(color='#2563eb', width=2.5), marker=dict(size=5),
            name='Rebound (CSV)',
            hovertemplate="Vel: %{x:.1f} mm/s<br>Force: %{y:.0f} N<extra>CSV</extra>"))

    # Model curves
    mask_c = vel >= 0
    mask_r = vel < 0
    fig.add_trace(go.Scatter(x=vel[mask_c], y=force[mask_c], mode='lines',
        line=dict(color='#dc2626', width=2.0, dash=dash), name='Compression (Model)',
        hovertemplate="Vel: %{x:.1f} mm/s<br>Force: %{y:.0f} N<extra>Model</extra>"))
    fig.add_trace(go.Scatter(x=vel[mask_r], y=force[mask_r], mode='lines',
        line=dict(color='#2563eb', width=2.0, dash=dash), name='Rebound (Model)',
        hovertemplate="Vel: %{x:.1f} mm/s<br>Force: %{y:.0f} N<extra>Model</extra>"))
    fig.add_vline(x=blowoff_v, line_dash="dash", line_color="red", annotation_text="Blow-off")
    fig.add_vline(x=-blowoff_v, line_dash="dash", line_color="blue", annotation_text="Blow-off")
    fig.update_layout(xaxis_title='Velocity [mm/s]', yaxis_title='Force [N]',
        height=350, margin=dict(l=60, r=20, t=30, b=40), title='Damper F-V Curve')
    return fig


def build_bushing_stiffness_curve(k_ax, k_ry, k_rz, harden_disp, harden_factor):
    """Bushing stiffness curves (axial + radial) with hardening"""
    from vehicle.components.bushing import BushingProperties
    bush = BushingProperties(name='temp', location=np.zeros(3),
        k_axial=k_ax, k_radial_y=k_ry, k_radial_z=k_rz,
        hardening_disp_mm=harden_disp, hardening_factor=harden_factor)

    disp = np.linspace(-15, 15, 200)
    f_axial = np.array([bush.force_static(np.array([d, 0, 0]))[0] for d in disp])
    f_radial_y = np.array([bush.force_static(np.array([0, d, 0]))[1] for d in disp])
    f_radial_z = np.array([bush.force_static(np.array([0, 0, d]))[2] for d in disp])

    fig = make_subplots(rows=1, cols=3, subplot_titles=[
        'Axial X (fore-aft)', 'Radial Y (lateral)', 'Radial Z (vertical)'])
    fig.add_trace(go.Scatter(x=disp, y=f_axial, line=dict(color='#2563eb', width=2),
        hovertemplate="Disp: %{x:.2f} mm<br>F: %{y:.0f} N<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=disp, y=f_radial_y, line=dict(color='#dc2626', width=2),
        hovertemplate="Disp: %{x:.2f} mm<br>F: %{y:.0f} N<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=disp, y=f_radial_z, line=dict(color='#16a34a', width=2),
        hovertemplate="Disp: %{x:.2f} mm<br>F: %{y:.0f} N<extra></extra>"), 1, 3)
    for c in range(1, 4):
        fig.update_xaxes(title_text='Displacement [mm]', row=1, col=c)
        fig.update_yaxes(title_text='Force [N]', row=1, col=c)
    fig.update_layout(height=320, margin=dict(l=50, r=20, t=40, b=40), showlegend=False)
    return fig


def build_arb_curve(k_arb_N_per_mm, max_deflection_mm=40.0):
    """Anti-Roll Bar force-deflection curve"""
    disp = np.linspace(-max_deflection_mm, max_deflection_mm, 100)
    force = k_arb_N_per_mm * disp
    fig = go.Figure(go.Scatter(x=disp, y=force, line=dict(color='#9333ea', width=2.5),
        hovertemplate="Disp: %{x:.2f} mm<br>Force: %{y:.1f} N<extra></extra>"))
    fig.update_layout(xaxis_title='Deflection [mm]', yaxis_title='Force [N]',
        height=300, margin=dict(l=60, r=20, t=30, b=40), title='ARB Force-Deflection')
    return fig


# ══════════════════════════════════════════════
# 2D MULTI-VIEW KINEMATIC VIEWERS
# ══════════════════════════════════════════════

def _add_tire_circle(fig, hp, x_idx, y_idx, row, col, tire_radius_mm=316.5,
                     show_legend=False, muted=False, wc_override=None):
    """Add an imaginary tire outline at wheel center for orientation reference"""
    wc = wc_override if wc_override is not None else hp['wheel_center']
    line_color = 'rgba(120,120,120,0.45)' if muted else 'rgba(120,120,120,0.8)'
    # Tire outline
    theta = np.linspace(0, 2 * np.pi, 60)
    if x_idx == 1 and y_idx == 2:
        # Rear view (Y-Z): nearly line (thin in Y, tall in Z)
        cx = wc[1] + 10.0 * np.cos(theta)
        cy = wc[2] + tire_radius_mm * np.sin(theta)
    elif x_idx == 0 and y_idx == 2:
        # Side view (X-Z): full circle
        cx = wc[0] + tire_radius_mm * np.cos(theta)
        cy = wc[2] + tire_radius_mm * np.sin(theta)
    elif x_idx == 0 and y_idx == 1:
        # Top view (X-Y): nearly line (thin in X, long in Y)
        cx = wc[0] + 10.0 * np.cos(theta)
        cy = wc[1] + tire_radius_mm * np.sin(theta)
    else:
        return
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode='lines',
        line=dict(color=line_color, width=2, dash='dot'),
        name='Tire', showlegend=show_legend,
        hovertemplate="Tire contour<extra></extra>",
    ), row, col)


def _add_2d_links_front(fig, hp, x_idx, y_idx, row, col, view_name, muted=False,
                        wc_override=None, show_legend=False):
    """Add front MacPherson links to 2D subplot"""
    # Tire circle first (background)
    _add_tire_circle(fig, hp, x_idx, y_idx, row, col, show_legend=show_legend,
        muted=muted, wc_override=wc_override)

    links = [
        ('LCA Front', 'LCA_front_inner', 'LCA_outer', '#2563eb'),
        ('LCA Rear', 'LCA_rear_inner', 'LCA_outer', '#3b82f6'),
        ('Strut', 'strut_lower', 'strut_upper', '#dc2626'),
        ('Tie Rod', 'tie_rod_inner', 'tie_rod_outer', '#16a34a'),
    ]
    for name, k1, k2, color in links:
        line_color = 'rgba(120,120,120,0.45)' if muted else color
        fig.add_trace(go.Scatter(
            x=[hp[k1][x_idx], hp[k2][x_idx]], y=[hp[k1][y_idx], hp[k2][y_idx]],
            mode='lines+markers', line=dict(color=line_color, width=3),
            marker=dict(size=5, color=line_color), name=name,
            showlegend=(row == 1 and col == 1 and show_legend),
            hovertemplate=(f"<b>{name}</b><br>"
                f"{['X','Y','Z'][x_idx]}: %{{x:.1f}}<br>"
                f"{['X','Y','Z'][y_idx]}: %{{y:.1f}}<extra></extra>"),
        ), row, col)
    wc = wc_override if wc_override is not None else hp['wheel_center']
    wc_color = 'rgba(120,120,120,0.45)' if muted else 'black'
    fig.add_trace(go.Scatter(
        x=[wc[x_idx]], y=[wc[y_idx]],
        mode='markers', marker=dict(size=10, color=wc_color, symbol='diamond'),
        name='WC', showlegend=(row == 1 and col == 1 and show_legend),
    ), row, col)


def _add_2d_links_rear(fig, hp, x_idx, y_idx, row, col, view_name, muted=False,
                       wc_override=None, show_legend=False):
    """Add rear multi-link arms to 2D subplot"""
    # Tire circle first (background)
    _add_tire_circle(fig, hp, x_idx, y_idx, row, col, show_legend=show_legend,
        muted=muted, wc_override=wc_override)

    arms = [
        ('Trailing', 'trailing_arm_front_inner', 'trailing_arm_outer', '#2563eb'),
        ('Upper', 'upper_arm_inner', 'upper_arm_outer', '#dc2626'),
        ('Lwr Front', 'lower_front_arm_inner', 'lower_front_arm_outer', '#16a34a'),
        ('Lwr Rear', 'lower_rear_arm_inner', 'lower_rear_arm_outer', '#ea580c'),
    ]
    for name, k1, k2, color in arms:
        line_color = 'rgba(120,120,120,0.45)' if muted else color
        fig.add_trace(go.Scatter(
            x=[hp[k1][x_idx], hp[k2][x_idx]], y=[hp[k1][y_idx], hp[k2][y_idx]],
            mode='lines+markers', line=dict(color=line_color, width=3),
            marker=dict(size=5, color=line_color), name=name,
            showlegend=(row == 1 and col == 1 and show_legend),
        ), row, col)
    fig.add_trace(go.Scatter(
        x=[hp['spring_lower'][x_idx], hp['spring_upper'][x_idx]],
        y=[hp['spring_lower'][y_idx], hp['spring_upper'][y_idx]],
        mode='lines', line=dict(color='rgba(120,120,120,0.45)' if muted else '#9333ea', width=3, dash='dash'),
        name='Spring', showlegend=(row == 1 and col == 1 and show_legend),
    ), row, col)
    wc = wc_override if wc_override is not None else hp['wheel_center']
    wc_color = 'rgba(120,120,120,0.45)' if muted else 'black'
    fig.add_trace(go.Scatter(
        x=[wc[x_idx]], y=[wc[y_idx]],
        mode='markers', marker=dict(size=10, color=wc_color, symbol='diamond'),
        name='WC', showlegend=False,
    ), row, col)


def build_2d_views(hp, susp_type='front', kc_results=None, travel_idx=None):
    """Create 1x3 multi-view: Front (Y-Z), Side (X-Z), Top (X-Y)"""
    views = [('Rear View (Y-Z)', 1, 2), ('Side View (X-Z)', 0, 2), ('Top View (X-Y)', 0, 1)]
    axis_labels = ['X [mm]', 'Y [mm]', 'Z [mm]']

    fig = make_subplots(rows=1, cols=3, subplot_titles=[v[0] for v in views],
        horizontal_spacing=0.06)

    for col_i, (title, xi, yi) in enumerate(views, 1):
        # Static baseline (muted)
        if susp_type == 'front':
            _add_2d_links_front(fig, hp, xi, yi, 1, col_i, title, muted=True,
                show_legend=(col_i == 1))
        else:
            _add_2d_links_rear(fig, hp, xi, yi, 1, col_i, title, muted=True,
                show_legend=(col_i == 1))

        # Moving overlay (colored)
        if kc_results is not None and travel_idx is not None:
            r = kc_results[travel_idx]
            if r.error is None:
                if susp_type == 'front':
                    hp_move = dict(hp)
                    hp_move['LCA_outer'] = r.lca_outer
                    hp_move['strut_lower'] = r.strut_lower
                    hp_move['tie_rod_outer'] = r.tie_rod_outer
                    _add_2d_links_front(fig, hp_move, xi, yi, 1, col_i, title,
                        muted=False, wc_override=r.wheel_center, show_legend=False)
                else:
                    hp_move = dict(hp)
                    hp_move['trailing_arm_outer'] = r.trailing_arm_outer
                    hp_move['upper_arm_outer'] = r.upper_arm_outer
                    hp_move['lower_front_arm_outer'] = r.lower_front_arm_outer
                    hp_move['lower_rear_arm_outer'] = r.lower_rear_arm_outer
                    _add_2d_links_rear(fig, hp_move, xi, yi, 1, col_i, title,
                        muted=False, wc_override=r.wheel_center, show_legend=False)
        fig.update_xaxes(title_text=axis_labels[xi], row=1, col=col_i, scaleanchor=f"y{col_i}" if col_i > 1 else "y")
        fig.update_yaxes(title_text=axis_labels[yi], row=1, col=col_i)

    fig.update_layout(height=420, margin=dict(l=50, r=20, t=40, b=40))
    return fig


# ══════════════════════════════════════════════
# 3D VIEWERS (same as before, kept compact)
# ══════════════════════════════════════════════

def _tire_circle_3d(hp, tire_radius_mm=316.5, wc_override=None):
    """Generate 3D tire circle points in the Y-Z plane at wheel center"""
    wc = wc_override if wc_override is not None else hp['wheel_center']
    theta = np.linspace(0, 2 * np.pi, 60)
    # Tire sits in the Y-Z plane (perpendicular to axle), circle around WC
    # For 3D, show as circle in X-Z plane (visible from side)
    tx_side = wc[0] + tire_radius_mm * np.cos(theta)
    tz_side = wc[2] + tire_radius_mm * np.sin(theta)
    ty_side = np.full_like(theta, wc[1])
    return tx_side, ty_side, tz_side


def build_3d_front(hp, kc_results=None, travel_idx=None):
    """Front MacPherson 3D viewer, optionally animated at a wheel travel position"""
    fig = go.Figure()

    # Tire circle
    tx, ty, tz = _tire_circle_3d(hp)
    fig.add_trace(go.Scatter3d(
        x=tx, y=ty, z=tz, mode='lines',
        line=dict(color='rgba(120,120,120,0.35)', width=3, dash='dot'),
        name='Tire', hovertemplate="Tire contour<extra></extra>"))

    # Static baseline (muted)
    for ik, name, color in [('LCA_front_inner', 'LCA Front', '#2563eb'),
                              ('LCA_rear_inner', 'LCA Rear', '#3b82f6')]:
        fig.add_trace(go.Scatter3d(
            x=[hp[ik][0], hp['LCA_outer'][0]], y=[hp[ik][1], hp['LCA_outer'][1]],
            z=[hp[ik][2], hp['LCA_outer'][2]], mode='lines+markers',
            line=dict(color='rgba(120,120,120,0.45)', width=6),
            marker=dict(size=5, color='rgba(120,120,120,0.45)'), name=name,
            hovertemplate=f"<b>{name}</b><br>X:%{{x:.1f}}<br>Y:%{{y:.1f}}<br>Z:%{{z:.1f}}<extra></extra>"))

    fig.add_trace(go.Scatter3d(
        x=[hp['strut_lower'][0], hp['strut_upper'][0]],
        y=[hp['strut_lower'][1], hp['strut_upper'][1]],
        z=[hp['strut_lower'][2], hp['strut_upper'][2]],
        mode='lines+markers', line=dict(color='rgba(120,120,120,0.45)', width=8),
        marker=dict(size=6, color='rgba(120,120,120,0.45)'), name='Strut'))

    fig.add_trace(go.Scatter3d(
        x=[hp['tie_rod_inner'][0], hp['tie_rod_outer'][0]],
        y=[hp['tie_rod_inner'][1], hp['tie_rod_outer'][1]],
        z=[hp['tie_rod_inner'][2], hp['tie_rod_outer'][2]],
        mode='lines+markers', line=dict(color='rgba(120,120,120,0.45)', width=5),
        marker=dict(size=5, color='rgba(120,120,120,0.45)'), name='Tie Rod'))

    fig.add_trace(go.Scatter3d(
        x=[hp['wheel_center'][0]], y=[hp['wheel_center'][1]], z=[hp['wheel_center'][2]],
        mode='markers', marker=dict(size=12, color='rgba(120,120,120,0.6)', symbol='diamond'), name='WC'))

    # If K&C data with travel index, overlay displaced position
    if kc_results and travel_idx is not None:
        r = kc_results[travel_idx]
        if r.error is None:
            txm, tym, tzm = _tire_circle_3d(hp, wc_override=r.wheel_center)
            fig.add_trace(go.Scatter3d(
                x=txm, y=tym, z=tzm, mode='lines',
                line=dict(color='rgba(56,189,248,0.8)', width=4),
                name='Tire (Moving)', hovertemplate="Tire (moving)<extra></extra>"))
            for ik, name, color in [('LCA_front_inner', 'LCA Front', '#2563eb'),
                                      ('LCA_rear_inner', 'LCA Rear', '#3b82f6')]:
                fig.add_trace(go.Scatter3d(
                    x=[hp[ik][0], r.lca_outer[0]], y=[hp[ik][1], r.lca_outer[1]],
                    z=[hp[ik][2], r.lca_outer[2]], mode='lines+markers',
                    line=dict(color=color, width=6), marker=dict(size=5, color=color), name=f'{name} (Moving)'))
            fig.add_trace(go.Scatter3d(
                x=[r.strut_lower[0], hp['strut_upper'][0]],
                y=[r.strut_lower[1], hp['strut_upper'][1]],
                z=[r.strut_lower[2], hp['strut_upper'][2]],
                mode='lines+markers', line=dict(color='#dc2626', width=8),
                marker=dict(size=6, color='#dc2626'), name='Strut (Moving)'))
            fig.add_trace(go.Scatter3d(
                x=[hp['tie_rod_inner'][0], r.tie_rod_outer[0]],
                y=[hp['tie_rod_inner'][1], r.tie_rod_outer[1]],
                z=[hp['tie_rod_inner'][2], r.tie_rod_outer[2]],
                mode='lines+markers', line=dict(color='#16a34a', width=5),
                marker=dict(size=5, color='#16a34a'), name='Tie Rod (Moving)'))
            fig.add_trace(go.Scatter3d(
                x=[r.lca_outer[0]], y=[r.lca_outer[1]], z=[r.lca_outer[2]],
                mode='markers', marker=dict(size=8, color='cyan', symbol='circle'),
                name=f'LCA outer @{r.wheel_travel_mm:.0f}mm'))
            fig.add_trace(go.Scatter3d(
                x=[r.wheel_center[0]], y=[r.wheel_center[1]], z=[r.wheel_center[2]],
                mode='markers', marker=dict(size=10, color='magenta', symbol='diamond'),
                name=f'WC @{r.wheel_travel_mm:.0f}mm'))

    fig.update_layout(scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))),
        margin=dict(l=0, r=0, t=30, b=0), height=500, title=dict(text='Front MacPherson', x=0.5))
    return fig


def build_3d_rear(hp, kc_results=None, travel_idx=None):
    """Rear Multi-Link 3D viewer"""
    fig = go.Figure()

    # Tire circle
    tx, ty, tz = _tire_circle_3d(hp)
    fig.add_trace(go.Scatter3d(
        x=tx, y=ty, z=tz, mode='lines',
        line=dict(color='rgba(120,120,120,0.35)', width=3, dash='dot'),
        name='Tire', hovertemplate="Tire contour<extra></extra>"))

    arms = [('Trailing', 'trailing_arm_front_inner', 'trailing_arm_outer', '#2563eb'),
            ('Upper', 'upper_arm_inner', 'upper_arm_outer', '#dc2626'),
            ('Lwr Front', 'lower_front_arm_inner', 'lower_front_arm_outer', '#16a34a'),
            ('Lwr Rear', 'lower_rear_arm_inner', 'lower_rear_arm_outer', '#ea580c')]
    for name, ik, ok, color in arms:
        fig.add_trace(go.Scatter3d(
            x=[hp[ik][0], hp[ok][0]], y=[hp[ik][1], hp[ok][1]], z=[hp[ik][2], hp[ok][2]],
            mode='lines+markers', line=dict(color='rgba(120,120,120,0.45)', width=6),
            marker=dict(size=5, color='rgba(120,120,120,0.45)'), name=name))

    fig.add_trace(go.Scatter3d(
        x=[hp['spring_lower'][0], hp['spring_upper'][0]],
        y=[hp['spring_lower'][1], hp['spring_upper'][1]],
        z=[hp['spring_lower'][2], hp['spring_upper'][2]],
        mode='lines', line=dict(color='rgba(120,120,120,0.45)', width=6, dash='dash'), name='Spring'))
    fig.add_trace(go.Scatter3d(
        x=[hp['wheel_center'][0]], y=[hp['wheel_center'][1]], z=[hp['wheel_center'][2]],
        mode='markers', marker=dict(size=12, color='rgba(120,120,120,0.6)', symbol='diamond'), name='WC'))

    if kc_results and travel_idx is not None:
        r = kc_results[travel_idx]
        if r.error is None:
            txm, tym, tzm = _tire_circle_3d(hp, wc_override=r.wheel_center)
            fig.add_trace(go.Scatter3d(
                x=txm, y=tym, z=tzm, mode='lines',
                line=dict(color='rgba(56,189,248,0.8)', width=4),
                name='Tire (Moving)', hovertemplate="Tire (moving)<extra></extra>"))
            for name, ik, ok, color in arms:
                pt = getattr(r, ok, None)
                if pt is None:
                    continue
                fig.add_trace(go.Scatter3d(
                    x=[hp[ik][0], pt[0]],
                    y=[hp[ik][1], pt[1]],
                    z=[hp[ik][2], pt[2]],
                    mode='lines+markers', line=dict(color=color, width=6),
                    marker=dict(size=5, color=color), name=f'{name} (Moving)'))
            fig.add_trace(go.Scatter3d(
                x=[r.wheel_center[0]], y=[r.wheel_center[1]], z=[r.wheel_center[2]],
                mode='markers', marker=dict(size=10, color='magenta', symbol='diamond'),
                name=f'WC @{r.wheel_travel_mm:.0f}mm'))

    fig.update_layout(scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))),
        margin=dict(l=0, r=0, t=30, b=0), height=500, title=dict(text='Rear Multi-Link', x=0.5))
    return fig


# ══════════════════════════════════════════════
# K&C PLOTS
# ══════════════════════════════════════════════

def build_kc_plots(kc_data, title_prefix, kc_data_compare=None, compare_label='After Compliance'):
    """K&C 2x2 subplot, optionally with comparison overlay"""
    ok = [x for x in kc_data if x.error is None]
    if not ok:
        return go.Figure().update_layout(title="No converged K&C data")

    tr = [x.wheel_travel_mm for x in ok]
    metrics = {
        'Camber [deg]': ([x.camber_deg for x in ok], '#2563eb'),
        'Toe [deg]': ([x.toe_deg for x in ok], '#dc2626'),
        'Track Change [mm]': ([x.track_change_mm for x in ok], '#16a34a'),
        'Motion Ratio': ([x.motion_ratio for x in ok], '#ea580c'),
    }

    fig = make_subplots(rows=2, cols=2,
        subplot_titles=[f'{title_prefix} {k}' for k in metrics.keys()],
        vertical_spacing=0.16, horizontal_spacing=0.08)

    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (name, (vals, color)), (r, c) in zip(metrics.items(), positions):
        fig.add_trace(go.Scatter(x=tr, y=vals, mode='lines+markers',
            marker=dict(size=3), line=dict(color=color, width=2),
            name=f'{name} (Kinematic)', legendgroup=name,
            hovertemplate=f"Travel: %{{x:.1f}} mm<br>{name}: %{{y:.4f}}<extra></extra>",
        ), r, c)

    # Overlay comparison data (e.g., compliance-corrected)
    if kc_data_compare is not None:
        ok2 = [x for x in kc_data_compare if x.error is None]
        if ok2:
            tr2 = [x.wheel_travel_mm for x in ok2]
            metrics2 = [
                [x.camber_deg for x in ok2], [x.toe_deg for x in ok2],
                [x.track_change_mm for x in ok2], [x.motion_ratio for x in ok2],
            ]
            for vals2, (r, c), (name, (_, color)) in zip(metrics2, positions, metrics.items()):
                fig.add_trace(go.Scatter(x=tr2, y=vals2, mode='lines',
                    line=dict(color=color, width=2, dash='dash'),
                    name=f'{name} ({compare_label})', legendgroup=name,
                    hovertemplate=f"Travel: %{{x:.1f}} mm<br>{name}: %{{y:.4f}}<extra>{compare_label}</extra>",
                ), r, c)

    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(title_text='Wheel Travel [mm]', row=i, col=j, title_standoff=12)

    fig.update_layout(height=650, margin=dict(l=60, r=20, t=70, b=60))
    return fig


# ══════════════════════════════════════════════
# COMPONENT LENGTH / ANGLE TABLE
# ══════════════════════════════════════════════

def build_component_lengths_front(kc_data, hp):
    """Compute front component lengths & angles across travel"""
    ok = [x for x in kc_data if x.error is None]
    if not ok:
        return pd.DataFrame(), go.Figure()

    rows = []
    for r in ok:
        strut_len = np.linalg.norm(np.array(hp['strut_upper']) - r.strut_lower)
        tierod_len = np.linalg.norm(np.array(hp['tie_rod_inner']) - r.tie_rod_outer)
        lca_front_len = np.linalg.norm(np.array(hp['LCA_front_inner']) - r.lca_outer)
        lca_rear_len = np.linalg.norm(np.array(hp['LCA_rear_inner']) - r.lca_outer)
        # LCA angle: angle of LCA outer relative to horizontal
        lca_vec = r.lca_outer - np.array(hp['LCA_front_inner'])
        lca_angle = np.degrees(np.arctan2(lca_vec[2], np.sqrt(lca_vec[0]**2 + lca_vec[1]**2)))
        rows.append({
            'Travel [mm]': r.wheel_travel_mm,
            'Strut Length [mm]': strut_len,
            'Tie Rod Length [mm]': tierod_len,
            'LCA Front Len [mm]': lca_front_len,
            'LCA Rear Len [mm]': lca_rear_len,
            'LCA Elevation [deg]': lca_angle,
            'Camber [deg]': r.camber_deg,
            'Caster [deg]': r.caster_deg,
        })
    df = pd.DataFrame(rows)

    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        'Strut Length vs Travel', 'Tie Rod Length vs Travel',
        'LCA Elevation Angle vs Travel', 'Strut Compression vs Travel'])
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Strut Length [mm]'],
        line=dict(color='#dc2626', width=2), name='Strut'), 1, 1)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Tie Rod Length [mm]'],
        line=dict(color='#16a34a', width=2), name='Tie Rod'), 1, 2)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['LCA Elevation [deg]'],
        line=dict(color='#2563eb', width=2), name='LCA Angle'), 2, 1)
    # Strut compression = static_len - current_len
    static_len = df.loc[df['Travel [mm]'].abs().idxmin(), 'Strut Length [mm]']
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=static_len - df['Strut Length [mm]'],
        line=dict(color='#ea580c', width=2), name='Strut Comp'), 2, 2)
    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(title_text='Travel [mm]', row=i, col=j)
    fig.update_layout(height=480, margin=dict(l=50, r=20, t=40, b=40), showlegend=False)
    return df, fig


def build_component_lengths_rear(kc_data, hp):
    """Compute rear component lengths & angles across travel"""
    ok = [x for x in kc_data if x.error is None]
    if not ok:
        return pd.DataFrame(), go.Figure()

    rows = []
    for r in ok:
        trailing_len = np.linalg.norm(np.array(hp['trailing_arm_front_inner']) - r.trailing_arm_outer)
        upper_len = np.linalg.norm(np.array(hp['upper_arm_inner']) - r.upper_arm_outer)
        lf_len = np.linalg.norm(np.array(hp['lower_front_arm_inner']) - r.lower_front_arm_outer)
        lr_len = np.linalg.norm(np.array(hp['lower_rear_arm_inner']) - r.lower_rear_arm_outer)
        # Trailing arm angle
        ta_vec = r.trailing_arm_outer - np.array(hp['trailing_arm_front_inner'])
        ta_angle = np.degrees(np.arctan2(ta_vec[2], np.sqrt(ta_vec[0]**2 + ta_vec[1]**2)))
        rows.append({
            'Travel [mm]': r.wheel_travel_mm,
            'Spring Length [mm]': r.spring_length_mm,
            'Damper Length [mm]': r.damper_length_mm,
            'Trailing Arm [mm]': trailing_len,
            'Upper Arm [mm]': upper_len,
            'Lower Front [mm]': lf_len,
            'Lower Rear [mm]': lr_len,
            'Trailing Angle [deg]': ta_angle,
        })
    df = pd.DataFrame(rows)

    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        'Spring/Damper Length', 'Arm Lengths', 'Trailing Arm Angle', 'Spring Compression'])
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Spring Length [mm]'],
        line=dict(color='#9333ea', width=2), name='Spring'), 1, 1)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Damper Length [mm]'],
        line=dict(color='#dc2626', width=2, dash='dash'), name='Damper'), 1, 1)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Upper Arm [mm]'],
        line=dict(color='#dc2626', width=2), name='Upper'), 1, 2)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Lower Front [mm]'],
        line=dict(color='#16a34a', width=2), name='Lwr F'), 1, 2)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Lower Rear [mm]'],
        line=dict(color='#ea580c', width=2), name='Lwr R'), 1, 2)
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=df['Trailing Angle [deg]'],
        line=dict(color='#2563eb', width=2), name='Trail Ang'), 2, 1)
    static_spr = df.loc[df['Travel [mm]'].abs().idxmin(), 'Spring Length [mm]']
    fig.add_trace(go.Scatter(x=df['Travel [mm]'], y=static_spr - df['Spring Length [mm]'],
        line=dict(color='#9333ea', width=2), name='Spring Comp'), 2, 2)
    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(title_text='Travel [mm]', row=i, col=j)
    fig.update_layout(height=480, margin=dict(l=50, r=20, t=40, b=40))
    return df, fig


def build_direction_summary_front(kc_data, hp):
    ok = [x for x in kc_data if x.error is None]
    if not ok:
        return pd.DataFrame()

    def _unit(v):
        n = np.linalg.norm(v)
        if n == 0:
            return np.array([0.0, 0.0, 0.0])
        return v / n

    def _angle(u):
        elev = np.degrees(np.arctan2(u[2], np.sqrt(u[0]**2 + u[1]**2)))
        az = np.degrees(np.arctan2(u[1], u[0]))
        return elev, az

    comps = [
        ('Strut', lambda r: (hp['strut_upper'], r.strut_lower)),
        ('Tie Rod', lambda r: (hp['tie_rod_inner'], r.tie_rod_outer)),
        ('LCA Front', lambda r: (hp['LCA_front_inner'], r.lca_outer)),
        ('LCA Rear', lambda r: (hp['LCA_rear_inner'], r.lca_outer)),
    ]

    rows = []
    for name, get_pts in comps:
        lengths = []
        elevs = []
        azims = []
        for r in ok:
            p0, p1 = get_pts(r)
            vec = np.array(p1) - np.array(p0)
            lengths.append(np.linalg.norm(vec))
            u = _unit(vec)
            elev, az = _angle(u)
            elevs.append(elev)
            azims.append(az)
        lengths = np.array(lengths)
        elevs = np.array(elevs)
        azims = np.array(azims)
        rows.append({
            'Component': name,
            'Len Min [mm]': f"{lengths.min():.1f}",
            'Len Max [mm]': f"{lengths.max():.1f}",
            'Len Delta [mm]': f"{(lengths.max() - lengths.min()):.1f}",
            'Elev Delta [deg]': f"{(elevs.max() - elevs.min()):.2f}",
            'Azim Delta [deg]': f"{(azims.max() - azims.min()):.2f}",
        })
    return pd.DataFrame(rows)


def build_direction_summary_rear(kc_data, hp):
    ok = [x for x in kc_data if x.error is None]
    if not ok:
        return pd.DataFrame()

    def _unit(v):
        n = np.linalg.norm(v)
        if n == 0:
            return np.array([0.0, 0.0, 0.0])
        return v / n

    def _angle(u):
        elev = np.degrees(np.arctan2(u[2], np.sqrt(u[0]**2 + u[1]**2)))
        az = np.degrees(np.arctan2(u[1], u[0]))
        return elev, az

    comps = [
        ('Trailing Arm', lambda r: (hp['trailing_arm_front_inner'], r.trailing_arm_outer)),
        ('Upper Arm', lambda r: (hp['upper_arm_inner'], r.upper_arm_outer)),
        ('Lower Front', lambda r: (hp['lower_front_arm_inner'], r.lower_front_arm_outer)),
        ('Lower Rear', lambda r: (hp['lower_rear_arm_inner'], r.lower_rear_arm_outer)),
        ('Spring', lambda r: (hp['spring_upper'], hp['spring_lower'])),
        ('Damper', lambda r: (hp['damper_upper'], hp['damper_lower'])),
    ]

    rows = []
    for name, get_pts in comps:
        lengths = []
        elevs = []
        azims = []
        for r in ok:
            p0, p1 = get_pts(r)
            vec = np.array(p1) - np.array(p0)
            lengths.append(np.linalg.norm(vec))
            u = _unit(vec)
            elev, az = _angle(u)
            elevs.append(elev)
            azims.append(az)
        lengths = np.array(lengths)
        elevs = np.array(elevs)
        azims = np.array(azims)
        rows.append({
            'Component': name,
            'Len Min [mm]': f"{lengths.min():.1f}",
            'Len Max [mm]': f"{lengths.max():.1f}",
            'Len Delta [mm]': f"{(lengths.max() - lengths.min()):.1f}",
            'Elev Delta [deg]': f"{(elevs.max() - elevs.min()):.2f}",
            'Azim Delta [deg]': f"{(azims.max() - azims.min()):.2f}",
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════
# COMPLIANCE / RIDE PLOTS (reused from v1)
# ══════════════════════════════════════════════

def build_compliance_plots(front_lat, rear_lat):
    fig = make_subplots(rows=1, cols=3,
        subplot_titles=['Lateral Deflection', 'Camber Compliance', 'Toe Compliance'],
        horizontal_spacing=0.08)
    for data, name, color in [(front_lat, 'Front', '#2563eb'), (rear_lat, 'Rear', '#dc2626')]:
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.lateral_deflection_mm,
            name=name, line=dict(color=color, width=2),
            hovertemplate="F: %{x:.0f} N<br>Defl: %{y:.3f} mm<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.camber_compliance_deg,
            showlegend=False, line=dict(color=color, width=2)), 1, 2)
        fig.add_trace(go.Scatter(x=data.forces_N, y=data.toe_compliance_deg,
            showlegend=False, line=dict(color=color, width=2)), 1, 3)
    for c in range(1, 4):
        fig.update_xaxes(title_text='Force [N]', row=1, col=c)
    fig.update_yaxes(title_text='mm', row=1, col=1)
    fig.update_yaxes(title_text='deg', row=1, col=2)
    fig.update_yaxes(title_text='deg', row=1, col=3)
    fig.update_layout(height=400, margin=dict(l=60, r=20, t=50, b=40))
    return fig


def build_effective_rates_plot(front_eff, rear_eff):
    cats = ['Wheel Rate', 'w/ Bush', 'Damp Comp', 'Damp Reb', 'Bush Red %']
    fv = [front_eff['effective_spring_rate_N_per_mm'], front_eff['effective_wheel_rate_with_bush_N_per_mm'],
          front_eff['effective_damping_comp_Ns_per_mm'], front_eff['effective_damping_reb_Ns_per_mm'],
          front_eff['bush_reduction_pct']]
    rv = [rear_eff['effective_spring_rate_N_per_mm'], rear_eff['effective_wheel_rate_with_bush_N_per_mm'],
          rear_eff['effective_damping_comp_Ns_per_mm'], rear_eff['effective_damping_reb_Ns_per_mm'],
          rear_eff['bush_reduction_pct']]
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Front', x=cats, y=fv, marker_color='#4682b4'))
    fig.add_trace(go.Bar(name='Rear', x=cats, y=rv, marker_color='#f08080'))
    fig.update_layout(barmode='group', height=400, margin=dict(l=60, r=20, t=20, b=60), yaxis_title='Value')
    return fig


def build_radar_plot(sub_scores):
    cats = list(sub_scores.keys()) + [list(sub_scores.keys())[0]]
    vals = list(sub_scores.values()) + [list(sub_scores.values())[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=cats, fill='toself',
        line=dict(color='#2563eb', width=2), fillcolor='rgba(37,99,235,0.2)',
        hovertemplate="%{theta}: %{r:.1f}/10<extra></extra>"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 10])),
        margin=dict(l=60, r=60, t=30, b=30), height=320)
    return fig


def build_time_domain_plot(sim, iso):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sim.time_s, y=sim.accel_cg_z, name='Raw CG',
        line=dict(color='#93c5fd', width=1)))
    fig.add_trace(go.Scatter(x=sim.time_s, y=iso.weighted_accel, name='Wk Weighted',
        line=dict(color='#1d4ed8', width=1.5)))
    fig.update_layout(xaxis_title='Time [s]', yaxis_title='Accel [m/s²]',
        height=380, margin=dict(l=60, r=20, t=20, b=40))
    return fig


def build_psd_plot(iso):
    fig = go.Figure()
    if iso.freq_hz is not None:
        m = iso.freq_hz <= 80
        fig.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_unweighted[m], name='Unweighted',
            line=dict(color='#93c5fd', width=1.5)))
        fig.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_weighted[m], name='Weighted',
            line=dict(color='#1d4ed8', width=2)))
    fig.update_layout(xaxis_title='Hz', yaxis_title='PSD', xaxis_type='log', yaxis_type='log',
        height=380, margin=dict(l=60, r=20, t=20, b=40))
    return fig


def build_band_energy_plot(iso):
    if not iso.band_rms:
        return go.Figure()
    bands = list(iso.band_rms.keys())
    vals = list(iso.band_rms.values())
    colors = ['#1e40af', '#2563eb', '#3b82f6', '#60a5fa', '#93c5fd', '#bfdbfe']
    fig = go.Figure(go.Bar(x=bands, y=vals, marker_color=colors[:len(bands)],
        hovertemplate="Band: %{x}<br>RMS: %{y:.4f}<extra></extra>"))
    fig.update_layout(yaxis_title='Band RMS [m/s²]', height=350, margin=dict(l=60, r=20, t=20, b=40))
    return fig


# ══════════════════════════════════════════════
# EVENT ROAD SIMULATION
# ══════════════════════════════════════════════

def run_event_simulation(config_dir, front_eff, rear_eff, veh_cfg, event_type, event_params):
    """Run an event road simulation and return results"""
    from road.road_profile import generate_bump, generate_speed_bump, generate_expansion_joint
    from vehicle.dynamics.full_car import FullCarRideModel
    from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer

    sim_cfg = veh_cfg['simulation']
    dt = sim_cfg.get('dt_s', sim_cfg.get('default_dt_s', 0.001))

    if event_type == 'Half-Sine Bump':
        road = generate_bump('half_sine', event_params['height_mm'],
            event_params['length_mm'], event_params['speed_kmh'], dt)
    elif event_type == 'Pothole':
        road = generate_bump('pothole', event_params['height_mm'],
            event_params['length_mm'], event_params['speed_kmh'], dt)
    elif event_type == 'Trapezoidal Bump':
        road = generate_bump('trapezoidal', event_params['height_mm'],
            event_params['length_mm'], event_params['speed_kmh'], dt)
    elif event_type == 'Speed Bump':
        road = generate_speed_bump(event_params['speed_kmh'], dt)
    elif event_type == 'Expansion Joint':
        road = generate_expansion_joint(event_params['speed_kmh'],
            event_params.get('gap_mm', 30), event_params.get('step_mm', 10), dt)
    else:
        road = generate_bump('half_sine', 30, 300, 30, dt)

    # 4-wheel inputs
    wheelbase = (veh_cfg['vehicle']['cg_to_front_axle_mm'] + veh_cfg['vehicle']['cg_to_rear_axle_mm']) / 1000.0
    v = event_params['speed_kmh'] / 3.6
    delay_samples = int(wheelbase / v / dt) if v > 0 else 0

    road_4w = np.zeros((4, len(road.elevation_m)))
    road_4w[0] = road.elevation_m
    road_4w[1] = road.elevation_m
    if delay_samples > 0 and delay_samples < len(road.elevation_m):
        road_4w[2, delay_samples:] = road.elevation_m[:-delay_samples]
        road_4w[3, delay_samples:] = road.elevation_m[:-delay_samples]
    else:
        road_4w[2] = road.elevation_m
        road_4w[3] = road.elevation_m

    ride_model = FullCarRideModel.from_config(
        os.path.join(config_dir, 'vehicle.yaml'), front_eff, rear_eff)
    sim_result = ride_model.simulate(road_inputs=road_4w, time=road.time_s, method='RK45')

    evaluator = ISO2631Evaluator(fs=1.0 / dt)
    iso_result = evaluator.evaluate(sim_result.accel_cg_z, weighting='Wk')

    return road, sim_result, iso_result


def build_event_results(road, sim, iso):
    """Build comprehensive event simulation result plots"""
    fig = make_subplots(rows=3, cols=2, subplot_titles=[
        'Road Profile', 'CG Vertical Acceleration',
        'Suspension Deflection (FL)', 'Tire Deflection (FL)',
        'Sprung Mass Displacement', 'Pitch & Roll',
    ], vertical_spacing=0.12, horizontal_spacing=0.08)

    t = sim.time_s

    # Road profile
    fig.add_trace(go.Scatter(x=road.time_s, y=road.elevation_m * 1000, name='Road',
        line=dict(color='#713f12', width=2)), 1, 1)
    fig.update_yaxes(title_text='Elevation [mm]', row=1, col=1)

    # CG acceleration
    fig.add_trace(go.Scatter(x=t, y=sim.accel_cg_z, name='Raw',
        line=dict(color='#93c5fd', width=1)), 1, 2)
    fig.add_trace(go.Scatter(x=t, y=iso.weighted_accel, name='Wk',
        line=dict(color='#1d4ed8', width=1.5)), 1, 2)
    fig.update_yaxes(title_text='Accel [m/s²]', row=1, col=2)

    # Suspension deflection
    if sim.susp_deflection is not None:
        fig.add_trace(go.Scatter(x=t, y=sim.susp_deflection[0] * 1000, name='FL Susp',
            line=dict(color='#2563eb', width=1.5)), 2, 1)
        fig.add_trace(go.Scatter(x=t, y=sim.susp_deflection[2] * 1000, name='RL Susp',
            line=dict(color='#dc2626', width=1.5, dash='dash')), 2, 1)
    fig.update_yaxes(title_text='Deflection [mm]', row=2, col=1)

    # Tire deflection
    if sim.tire_deflection is not None:
        fig.add_trace(go.Scatter(x=t, y=sim.tire_deflection[0] * 1000, name='FL Tire',
            line=dict(color='#16a34a', width=1.5)), 2, 2)
        fig.add_trace(go.Scatter(x=t, y=sim.tire_deflection[2] * 1000, name='RL Tire',
            line=dict(color='#ea580c', width=1.5, dash='dash')), 2, 2)
    fig.update_yaxes(title_text='Deflection [mm]', row=2, col=2)

    # Sprung mass displacement
    fig.add_trace(go.Scatter(x=t, y=sim.z_s * 1000, name='Bounce',
        line=dict(color='#2563eb', width=2)), 3, 1)
    fig.update_yaxes(title_text='Displacement [mm]', row=3, col=1)

    # Pitch & Roll
    fig.add_trace(go.Scatter(x=t, y=np.degrees(sim.theta), name='Pitch',
        line=dict(color='#dc2626', width=2)), 3, 2)
    fig.add_trace(go.Scatter(x=t, y=np.degrees(sim.phi), name='Roll',
        line=dict(color='#16a34a', width=2)), 3, 2)
    fig.update_yaxes(title_text='Angle [deg]', row=3, col=2)

    for i in range(1, 4):
        for j in range(1, 3):
            fig.update_xaxes(title_text='Time [s]', row=i, col=j, title_standoff=12)

    fig.update_layout(height=820, margin=dict(l=60, r=20, t=70, b=60))
    return fig


# ══════════════════════════════════════════════
# HARDPOINT EDITOR + CSV UPLOAD
# ══════════════════════════════════════════════

def hardpoint_editor(hp_dict, key_prefix):
    """Editable hardpoint table + CSV upload"""
    rows = []
    for key, val in hp_dict.items():
        if isinstance(val, list) and len(val) == 3:
            rows.append({'Point': key, 'X (mm)': float(val[0]),
                'Y (mm)': float(val[1]), 'Z (mm)': float(val[2])})

    df = pd.DataFrame(rows)

    # CSV upload
    csv_file = st.file_uploader(f"Upload CSV ({key_prefix})", type=['csv'],
        key=f"csv_upload_{key_prefix}", help="CSV with columns: Point, X (mm), Y (mm), Z (mm)")
    if csv_file is not None:
        try:
            uploaded = pd.read_csv(csv_file)
            if all(c in uploaded.columns for c in ['Point', 'X (mm)', 'Y (mm)', 'Z (mm)']):
                for _, row in uploaded.iterrows():
                    mask = df['Point'] == row['Point']
                    if mask.any():
                        df.loc[mask, 'X (mm)'] = row['X (mm)']
                        df.loc[mask, 'Y (mm)'] = row['Y (mm)']
                        df.loc[mask, 'Z (mm)'] = row['Z (mm)']
                st.success(f"Loaded {len(uploaded)} points from CSV")
        except Exception as e:
            st.error(f"CSV parse error: {e}")

    edited = st.data_editor(df, key=f"hp_editor_{key_prefix}", use_container_width=True,
        hide_index=True, column_config={
            'Point': st.column_config.TextColumn('Point', disabled=True),
            'X (mm)': st.column_config.NumberColumn('X (mm)', format="%.1f", step=1.0),
            'Y (mm)': st.column_config.NumberColumn('Y (mm)', format="%.1f", step=1.0),
            'Z (mm)': st.column_config.NumberColumn('Z (mm)', format="%.1f", step=1.0),
        })

    # Download button
    csv_data = edited.to_csv(index=False)
    st.download_button(f"Download {key_prefix} CSV", csv_data,
        f"{key_prefix}_hardpoints.csv", "text/csv", key=f"dl_{key_prefix}")

    overrides = {}
    for _, row in edited.iterrows():
        name = row['Point']
        orig = hp_dict[name]
        new_val = [row['X (mm)'], row['Y (mm)'], row['Z (mm)']]
        if new_val != [float(orig[0]), float(orig[1]), float(orig[2])]:
            overrides[name] = new_val
    return overrides


# ══════════════════════════════════════════════
# ANALYSIS ENGINE
# ══════════════════════════════════════════════

def run_analysis_with_overrides(config_dir, road_class, speed_kmh,
                                 bush_f_vals, bush_r_vals, spring_f, spring_r,
                                 front_hp_overrides=None, rear_hp_overrides=None,
                                 k_arb_f=0.0, k_arb_r=0.0,
                                 total_mass_kg=None,
                                 front_unsprung_axle_kg=None,
                                 rear_unsprung_axle_kg=None):
    """Run full analysis pipeline with parameter overrides"""
    import yaml
    from main import create_bushing_sets
    from vehicle.kinematics.macpherson import MacPhersonKinematics
    from vehicle.kinematics.multilink import MultiLinkKinematics
    from vehicle.compliance.compliance_test import ComplianceAnalyzer
    from vehicle.dynamics.full_car import FullCarRideModel
    from road.road_profile import generate_iso8608_road_fft
    from evaluation.iso2631 import ISO2631Evaluator, RideComfortScorer

    with open(os.path.join(config_dir, 'front_macpherson.yaml'), 'r') as f:
        front_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'rear_multilink.yaml'), 'r') as f:
        rear_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'vehicle.yaml'), 'r') as f:
        veh_cfg = yaml.safe_load(f)

    if front_hp_overrides:
        for key, val in front_hp_overrides.items():
            front_cfg['hardpoints'][key] = val
    if rear_hp_overrides:
        for key, val in rear_hp_overrides.items():
            rear_cfg['hardpoints'][key] = val

    # Bushing overrides
    bush_map_f = {'LCA Front': 'LCA_front', 'LCA Rear': 'LCA_rear', 'Strut Upper': 'strut_upper'}
    for label, cfg_key in bush_map_f.items():
        if label in bush_f_vals:
            front_cfg['bushings'][cfg_key]['k_radial_y'] = bush_f_vals[label]
            front_cfg['bushings'][cfg_key]['k_radial_z'] = bush_f_vals[label]
    bush_map_r = {'Trailing': 'trailing_arm', 'Upper': 'upper_arm',
                  'Lower Front': 'lower_front_arm', 'Lower Rear': 'lower_rear_arm'}
    for label, cfg_key in bush_map_r.items():
        if label in bush_r_vals:
            rear_cfg['bushings'][cfg_key]['k_radial_y'] = bush_r_vals[label]
            rear_cfg['bushings'][cfg_key]['k_radial_z'] = bush_r_vals[label]

    front_cfg['spring']['rate_N_per_mm'] = spring_f
    rear_cfg['spring']['rate_N_per_mm'] = spring_r
    if total_mass_kg is not None:
        veh_cfg['vehicle']['total_mass_kg'] = float(total_mass_kg)
    if front_unsprung_axle_kg is not None:
        veh_cfg['vehicle']['front_unsprung_mass_per_wheel_kg'] = float(front_unsprung_axle_kg) / 2.0
    if rear_unsprung_axle_kg is not None:
        veh_cfg['vehicle']['rear_unsprung_mass_per_wheel_kg'] = float(rear_unsprung_axle_kg) / 2.0

    # Ensure road config exists (vehicle.yaml may only define simulation defaults)
    road_cfg = veh_cfg.get('road')
    if road_cfg is None:
        road_cfg = {}
        veh_cfg['road'] = road_cfg
    road_cfg['default_class'] = road_class
    road_cfg['speed_kmh'] = speed_kmh

    # K&C
    front_kin = MacPhersonKinematics(front_cfg['hardpoints'])
    rear_kin = MultiLinkKinematics(rear_cfg['hardpoints'])
    front_kc = front_kin.sweep_wheel_travel((-80, 80), steps=81)
    rear_kc = rear_kin.sweep_wheel_travel((-80, 80), steps=81)
    front_static = next((r for r in front_kc if abs(r.wheel_travel_mm) < 0.5), front_kc[len(front_kc)//2])
    rear_static = next((r for r in rear_kc if abs(r.wheel_travel_mm) < 0.5), rear_kc[len(rear_kc)//2])

    # Compliance
    front_bushings, rear_bushings = create_bushing_sets(front_cfg, rear_cfg)
    front_comp = ComplianceAnalyzer(front_bushings, front_cfg['hardpoints'], 'macpherson')
    rear_comp = ComplianceAnalyzer(rear_bushings, rear_cfg['hardpoints'], 'multilink')
    front_lat = front_comp.run_lateral_force_test()
    rear_lat = rear_comp.run_lateral_force_test()
    front_long = front_comp.run_longitudinal_force_test()
    rear_long = rear_comp.run_longitudinal_force_test()

    f_mr = front_static.motion_ratio if front_static.motion_ratio > 0 else 0.7
    r_mr = rear_static.motion_ratio if rear_static.motion_ratio > 0 else 0.65
    front_eff = front_comp.get_effective_rates(
        front_cfg['spring']['rate_N_per_mm'], front_cfg['damper']['compression_Ns_per_mm'],
        front_cfg['damper']['rebound_Ns_per_mm'], f_mr)
    rear_eff = rear_comp.get_effective_rates(
        rear_cfg['spring']['rate_N_per_mm'], rear_cfg['damper']['compression_Ns_per_mm'],
        rear_cfg['damper']['rebound_Ns_per_mm'], r_mr)

    # Road + Sim
    sim_cfg = veh_cfg['simulation']
    duration_s = sim_cfg.get('duration_s', sim_cfg.get('default_duration_s', 10.0))
    dt_s = sim_cfg.get('dt_s', sim_cfg.get('default_dt_s', 0.001))
    road = generate_iso8608_road_fft(
        road_class=road_cfg.get('default_class', sim_cfg.get('default_road_class', 'B')),
        velocity_kmh=road_cfg.get('speed_kmh', sim_cfg.get('default_velocity_kmh', 80.0)),
        duration_s=duration_s,
        dt_s=dt_s,
    )

    wheelbase = (veh_cfg['vehicle']['cg_to_front_axle_mm'] + veh_cfg['vehicle']['cg_to_rear_axle_mm']) / 1000.0
    v = road_cfg.get('speed_kmh', sim_cfg.get('default_velocity_kmh', 80.0)) / 3.6
    delay = int(wheelbase / v / dt_s) if v > 0 else 0
    road_4w = np.zeros((4, len(road.elevation_m)))
    road_4w[0] = road_4w[1] = road.elevation_m
    if delay > 0:
        road_4w[2, delay:] = road.elevation_m[:-delay]
        road_4w[3, delay:] = road.elevation_m[:-delay]
    else:
        road_4w[2] = road_4w[3] = road.elevation_m

    ride_model = FullCarRideModel.from_config(
        os.path.join(config_dir, 'vehicle.yaml'),
        front_eff, rear_eff,
        k_arb_f=k_arb_f,
        k_arb_r=k_arb_r,
        total_mass_kg=veh_cfg['vehicle'].get('total_mass_kg'),
        m_u_f=veh_cfg['vehicle'].get('front_unsprung_mass_per_wheel_kg'),
        m_u_r=veh_cfg['vehicle'].get('rear_unsprung_mass_per_wheel_kg'),
        damper_comp_f=front_cfg['damper'].get('fv_curve_comp'),
        damper_reb_f=front_cfg['damper'].get('fv_curve_reb'),
        damper_comp_r=rear_cfg['damper'].get('fv_curve_comp'),
        damper_reb_r=rear_cfg['damper'].get('fv_curve_reb'),
    )
    sim_result = ride_model.simulate(road_inputs=road_4w, time=road.time_s, method=sim_cfg.get('solver', 'RK45'))

    evaluator = ISO2631Evaluator(fs=1.0 / dt_s)
    scorer = RideComfortScorer()
    iso_result = evaluator.evaluate(sim_result.accel_cg_z, weighting='Wk')
    score = scorer.score(iso_result)
    seat_result = evaluator.compute_seat_factor(sim_result.accel_seat_z, sim_result.accel_floor_z)

    return {
        'config': {'front': front_cfg, 'rear': rear_cfg, 'vehicle': veh_cfg},
        'kc': {'front': front_kc, 'rear': rear_kc},
        'kc_static': {'front': front_static, 'rear': rear_static},
        'compliance': {'front_lateral': front_lat, 'rear_lateral': rear_lat,
            'front_longitudinal': front_long, 'rear_longitudinal': rear_long},
        'effective_rates': {'front': front_eff, 'rear': rear_eff},
        'road': road, 'simulation': sim_result, 'iso2631': iso_result,
        'seat_factor': seat_result, 'score': score,
    }


# ══════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════

def main():
    config_dir = os.path.join(PROJECT_ROOT, 'config')

    st.markdown("""
    <div style="background: linear-gradient(135deg, #1e3a5f 0%, #1e40af 100%);
                padding: 1rem 2rem; border-radius: 8px; margin-bottom: 1rem;">
        <h1 style="color: white; margin: 0; font-size: 1.8rem;">Vehicle Ride Comfort Analyzer v2</h1>
        <p style="color: rgba(255,255,255,0.7); margin: 0.2rem 0 0 0; font-size: 0.9rem;">
            Front: MacPherson Strut / Rear: Multi-Link 4-Arm | Components + K&C + Compliance + R&H
        </p>
    </div>""", unsafe_allow_html=True)

    # ── Sidebar: only simulation settings ──
    with st.sidebar:
        st.header("Simulation Settings")
        st.caption("Road & speed for ride analysis. Component parameters are in the **Components** tab.")
        road_class = st.selectbox("Road Class (ISO 8608)", ['A', 'B', 'C', 'D'], index=1)
        speed_kmh = st.slider("Speed (km/h)", 20, 160, 80, step=10)

    # ── Tabs ──
    tabs = st.tabs(["Components", "K&C", "Compliance", "Analysis", "Ride", "Event R&H", "Parameters"])
    tab_comp, tab_kc, tab_compliance, tab_analysis, tab_ride, tab_event, tab_params = tabs

    # Load configs
    import yaml
    with open(os.path.join(config_dir, 'front_macpherson.yaml'), 'r') as f:
        default_front_cfg = yaml.safe_load(f)
    with open(os.path.join(config_dir, 'rear_multilink.yaml'), 'r') as f:
        default_rear_cfg = yaml.safe_load(f)

    # ══════════════════════════════════
    # TAB: Components
    # ══════════════════════════════════
    with tab_comp:
        st.subheader("Component Characteristic Curves")
        st.caption("All component parameters are defined here. Adjust values to see real-time curve "
                   "updates. These values feed directly into the analysis pipeline when you click **Run**.")
        with st.expander("How component properties flow into the full-car model / 전체 적용 흐름"):
            st.caption("Data flow from component/vehicle inputs to ride comfort outputs.")
            st.plotly_chart(build_dataflow_graph(), use_container_width=True, key="flow_sankey")
            st.caption(
                "Legend: CSV/YAML = component & vehicle files, Components = spring/damper/bush/tire/ARB, "
                "K&C = geometry & motion ratio, Compliance = bushing effects, "
                "Effective Rates = wheel rate & damping, Road Input = ISO 8608 profile, "
                "Full-Car ODE = 7-DOF vertical model, ISO 2631 = weighting & metrics, "
                "Ride Score = comfort grade."
            )
            st.markdown("**Component detail flows**")
            cf_tabs = st.tabs(["Spring", "Damper", "Bushing"])
            with cf_tabs[0]:
                st.plotly_chart(build_component_flow_graph("spring"),
                    use_container_width=True, key="flow_spring")
            with cf_tabs[1]:
                st.plotly_chart(build_component_flow_graph("damper"),
                    use_container_width=True, key="flow_damper")
            with cf_tabs[2]:
                st.plotly_chart(build_component_flow_graph("bushing"),
                    use_container_width=True, key="flow_bushing")
            st.markdown("**Main equations used**")
            st.markdown(
                "- **Motion Ratio**: `MR = wheel_travel / spring_travel`\n"
                "- **Wheel Rate**: `k_w = k_s * MR^2`\n"
                "- **Effective Damping**: `c_w = c_s * MR^2` (avg comp/reb)\n"
                "- **Bushing Compliance**: used to reduce wheel rate / add compliance\n"
                "- **Full-Car ODE (7-DOF)**: `M q̈ + C q̇ + K q = F(road)`\n"
                "- **ISO 2631**: Wk weighting → `RMS`, `VDV`, `MTVV`, `Crest`\n"
            )

        comp_sub = st.tabs(["Spring", "Damper", "Bushing", "ARB"])

        with comp_sub[0]:
            st.markdown("**Spring Load-Deflection Curve**")
            sc1, sc2 = st.columns(2)
            with sc1:
                f_spr_cfg = default_front_cfg.get('spring', {})
                f_rate_default = float(f_spr_cfg.get('rate_N_per_mm', 28.0))
                f_free = float(f_spr_cfg.get('free_height_mm', 350.0))
                f_design = float(f_spr_cfg.get('design_height_mm', f_free - 30.0))
                f_preload = max(0.0, f_free - f_design)
                if 'f_spr_rate' not in st.session_state:
                    st.session_state['f_spr_rate'] = f_rate_default
                st.markdown("##### Front Spring")
                f_rate = st.number_input("Rate [N/mm]", 10.0, 80.0, f_rate_default, 1.0, key="f_spr_rate")
                f_bs_gap = st.number_input("Bump Stop Gap [mm]", 10.0, 100.0, 60.0, 5.0, key="f_bs_gap")
                f_bs_rate = st.number_input("Bump Stop Rate [N/mm]", 50.0, 500.0, 150.0, 10.0, key="f_bs_rate")
                f_reb_gap = st.number_input("Reb Stop Gap [mm]", 10.0, 100.0, 70.0, 5.0, key="f_reb_gap")
                f_reb_rate = st.number_input("Reb Stop Rate [N/mm]", 50.0, 500.0, 200.0, 10.0, key="f_reb_rate")
                st.plotly_chart(build_spring_ld_curve(f_rate, f_free, f_preload, f_bs_gap, f_bs_rate, f_reb_gap, f_reb_rate),
                    use_container_width=True, key="spr_f_curve")
            with sc2:
                r_spr_cfg = default_rear_cfg.get('spring', {})
                r_rate_default = float(r_spr_cfg.get('rate_N_per_mm', 32.0))
                r_free = float(r_spr_cfg.get('free_height_mm', 320.0))
                r_design = float(r_spr_cfg.get('design_height_mm', r_free - 25.0))
                r_preload = max(0.0, r_free - r_design)
                if 'r_spr_rate' not in st.session_state:
                    st.session_state['r_spr_rate'] = r_rate_default
                st.markdown("##### Rear Spring")
                r_rate = st.number_input("Rate [N/mm]", 10.0, 80.0, r_rate_default, 1.0, key="r_spr_rate")
                r_bs_gap = st.number_input("Bump Stop Gap [mm]", 10.0, 100.0, 60.0, 5.0, key="r_bs_gap")
                r_bs_rate = st.number_input("Bump Stop Rate [N/mm]", 50.0, 500.0, 150.0, 10.0, key="r_bs_rate")
                r_reb_gap = st.number_input("Reb Stop Gap [mm]", 10.0, 100.0, 70.0, 5.0, key="r_reb_gap")
                r_reb_rate = st.number_input("Reb Stop Rate [N/mm]", 50.0, 500.0, 200.0, 10.0, key="r_reb_rate")
                st.plotly_chart(build_spring_ld_curve(r_rate, r_free, r_preload, r_bs_gap, r_bs_rate, r_reb_gap, r_reb_rate),
                    use_container_width=True, key="spr_r_curve")
            spring_f = f_rate
            spring_r = r_rate

        with comp_sub[1]:
            st.markdown("**Damper Force-Velocity Curve**")
            dc1, dc2 = st.columns(2)
            with dc1:
                f_damp_cfg = default_front_cfg.get('damper', {})
                f_comp_default = float(f_damp_cfg.get('compression_Ns_per_mm', 1.5))
                f_reb_default = float(f_damp_cfg.get('rebound_Ns_per_mm', 4.0))
                if 'f_damp_comp' not in st.session_state:
                    st.session_state['f_damp_comp'] = f_comp_default
                if 'f_damp_reb' not in st.session_state:
                    st.session_state['f_damp_reb'] = f_reb_default
                st.markdown("##### Front Damper")
                f_comp_c = st.number_input("Comp [Ns/mm]", 0.5, 5.0, f_comp_default, 0.1, key="f_damp_comp")
                f_reb_c = st.number_input("Reb [Ns/mm]", 1.0, 10.0, f_reb_default, 0.1, key="f_damp_reb")
                f_blowoff = st.number_input("Blow-off [mm/s]", 50.0, 500.0, 200.0, 10.0, key="f_blowoff")
                st.plotly_chart(build_damper_force_curve(
                    f_comp_c, f_reb_c, f_blowoff, 0.4,
                    fv_comp=default_front_cfg['damper'].get('fv_curve_comp'),
                    fv_reb=default_front_cfg['damper'].get('fv_curve_reb'),
                ),
                    use_container_width=True, key="damp_f_curve")
            with dc2:
                r_damp_cfg = default_rear_cfg.get('damper', {})
                r_comp_default = float(r_damp_cfg.get('compression_Ns_per_mm', 1.8))
                r_reb_default = float(r_damp_cfg.get('rebound_Ns_per_mm', 4.5))
                if 'r_damp_comp' not in st.session_state:
                    st.session_state['r_damp_comp'] = r_comp_default
                if 'r_damp_reb' not in st.session_state:
                    st.session_state['r_damp_reb'] = r_reb_default
                st.markdown("##### Rear Damper")
                r_comp_c = st.number_input("Comp [Ns/mm]", 0.5, 5.0, r_comp_default, 0.1, key="r_damp_comp")
                r_reb_c = st.number_input("Reb [Ns/mm]", 1.0, 10.0, r_reb_default, 0.1, key="r_damp_reb")
                r_blowoff = st.number_input("Blow-off [mm/s]", 50.0, 500.0, 180.0, 10.0, key="r_blowoff")
                st.plotly_chart(build_damper_force_curve(
                    r_comp_c, r_reb_c, r_blowoff, 0.4,
                    fv_comp=default_rear_cfg['damper'].get('fv_curve_comp'),
                    fv_reb=default_rear_cfg['damper'].get('fv_curve_reb'),
                ),
                    use_container_width=True, key="damp_r_curve")

        with comp_sub[2]:
            st.markdown("**Bushing Stiffness Curves**")

            # Coordinate system guide
            st.info(
                "**Bushing Local Coordinate System (SAE)**\n\n"
                "| Direction | Axis | Vehicle Direction | Description |\n"
                "|-----------|------|-------------------|-------------|\n"
                "| **Axial (X)** | Along arm/link axis | Forward (+X) | Fore-aft compliance of the bushing. "
                "Soft axial = allows arm to move forward/backward. |\n"
                "| **Radial Y** | Perpendicular, lateral | Left (+Y) | Lateral compliance. "
                "Affects camber/toe compliance under cornering force. |\n"
                "| **Radial Z** | Perpendicular, vertical | Up (+Z) | Vertical compliance. "
                "Affects ride harshness and wheel-rate softening. |\n\n"
                "Hardening onset: beyond **harden disp** [mm], stiffness multiplied by **harden factor**."
            )

            bush_sel = st.selectbox("Select Bushing", [
                'Front LCA_front', 'Front LCA_rear', 'Front strut_upper',
                'Rear trailing_arm', 'Rear upper_arm', 'Rear lower_front_arm', 'Rear lower_rear_arm',
            ], key="bush_select")

            if bush_sel.startswith('Front'):
                bkey = bush_sel.split(' ')[1]
                bcfg = default_front_cfg['bushings'][bkey]
            else:
                bkey = bush_sel.split(' ')[1]
                bcfg = default_rear_cfg['bushings'][bkey]

            bc1, bc2 = st.columns([1, 3])
            with bc1:
                bk_ax = st.number_input("k_axial (X, fore-aft) [N/mm]", 50.0, 20000.0,
                    float(bcfg['k_axial']), 10.0, key="b_kax")
                bk_ry = st.number_input("k_radial_Y (lateral) [N/mm]", 100.0, 30000.0,
                    float(bcfg['k_radial_y']), 50.0, key="b_kry")
                bk_rz = st.number_input("k_radial_Z (vertical) [N/mm]", 100.0, 30000.0,
                    float(bcfg['k_radial_z']), 50.0, key="b_krz")
                bh_d = st.number_input("Harden onset [mm]", 1.0, 15.0,
                    float(bcfg['hardening_disp_mm']), 0.5, key="b_hd")
                bh_f = st.number_input("Harden factor", 1.0, 10.0,
                    float(bcfg['hardening_factor']), 0.5, key="b_hf")
            with bc2:
                st.plotly_chart(build_bushing_stiffness_curve(bk_ax, bk_ry, bk_rz, bh_d, bh_f),
                    use_container_width=True, key="bush_curve")

            # Summary table for all bushings used in analysis
            st.divider()
            st.markdown("**Bushing Stiffness for Analysis** (adjust per-bushing above, these are used in Run)")
            st.markdown("##### Front Bushings (N/mm)")
            bush_f = {}
            bf_cols = st.columns(3)
            front_bush_defaults = {
                'LCA Front': default_front_cfg['bushings']['LCA_front'],
                'LCA Rear': default_front_cfg['bushings']['LCA_rear'],
                'Strut Upper': default_front_cfg['bushings']['strut_upper'],
            }
            for i, (name, bcfg) in enumerate(front_bush_defaults.items()):
                default_val = float(bcfg.get('k_radial_y', 500.0))
                max_val = max(2000.0, default_val * 1.2)
                with bf_cols[i]:
                    bush_f[name] = st.number_input(
                        f"{name} k_rad", 100.0, max_val, float(default_val), 50.0, key=f"bf_{name}"
                    )

            st.markdown("##### Rear Bushings (N/mm)")
            bush_r = {}
            br_cols = st.columns(4)
            rear_bush_defaults = {
                'Trailing': default_rear_cfg['bushings']['trailing_arm'],
                'Upper': default_rear_cfg['bushings']['upper_arm'],
                'Lower Front': default_rear_cfg['bushings']['lower_front_arm'],
                'Lower Rear': default_rear_cfg['bushings']['lower_rear_arm'],
            }
            for i, (name, bcfg) in enumerate(rear_bush_defaults.items()):
                default_val = float(bcfg.get('k_radial_y', 500.0))
                max_val = max(2000.0, default_val * 1.2)
                with br_cols[i]:
                    bush_r[name] = st.number_input(
                        f"{name} k_rad", 100.0, max_val, float(default_val), 50.0, key=f"br_{name}"
                    )

        with comp_sub[3]:
            st.markdown("**Anti-Roll Bar Force-Deflection**")
            ac1, ac2 = st.columns(2)
            arb_f_default = float(default_front_cfg.get('stabilizer', {}).get('rate_N_per_mm', 0.0))
            arb_r_default = float(default_rear_cfg.get('stabilizer', {}).get('rate_N_per_mm', 0.0))
            arb_f_default = max(0.0, min(200.0, arb_f_default))
            arb_r_default = max(0.0, min(200.0, arb_r_default))
            if 'arb_f' not in st.session_state:
                st.session_state['arb_f'] = arb_f_default
            if 'arb_r' not in st.session_state:
                st.session_state['arb_r'] = arb_r_default
            with ac1:
                st.markdown("##### Front ARB")
                k_arb_f = st.number_input("Front ARB [N/mm]", 0.0, 200.0, arb_f_default, 5.0, key="arb_f")
                st.plotly_chart(build_arb_curve(k_arb_f), use_container_width=True, key="arb_f_curve")
            with ac2:
                st.markdown("##### Rear ARB")
                k_arb_r = st.number_input("Rear ARB [N/mm]", 0.0, 200.0, arb_r_default, 5.0, key="arb_r")
                st.plotly_chart(build_arb_curve(k_arb_r), use_container_width=True, key="arb_r_curve")

    # ── Parameters Tab ──
    with tab_params:
        st.subheader("Vehicle Mass")
        st.caption("Total is computed from axle sprung/unsprung + passenger weight.")
        try:
            import yaml
            with open(os.path.join(config_dir, 'vehicle.yaml'), 'r') as f:
                _veh_cfg = yaml.safe_load(f)
            vcfg = _veh_cfg.get('vehicle', {})
        except Exception:
            vcfg = {}

        f_unsprung_axle_default = float(vcfg.get('front_unsprung_mass_per_wheel_kg', 42.0)) * 2.0
        r_unsprung_axle_default = float(vcfg.get('rear_unsprung_mass_per_wheel_kg', 45.0)) * 2.0
        f_sprung_default = float(vcfg.get('front_sprung_mass_kg', 700.0))
        r_sprung_default = float(vcfg.get('rear_sprung_mass_kg', 700.0))
        passenger_default = float(vcfg.get('passenger_mass_kg', 75.0))

        if 'front_sprung_kg' not in st.session_state:
            st.session_state['front_sprung_kg'] = f_sprung_default
        if 'rear_sprung_kg' not in st.session_state:
            st.session_state['rear_sprung_kg'] = r_sprung_default
        if 'front_unsprung_axle_kg' not in st.session_state:
            st.session_state['front_unsprung_axle_kg'] = f_unsprung_axle_default
        if 'rear_unsprung_axle_kg' not in st.session_state:
            st.session_state['rear_unsprung_axle_kg'] = r_unsprung_axle_default
        if 'passenger_kg' not in st.session_state:
            st.session_state['passenger_kg'] = passenger_default

        mcol1, mcol2 = st.columns(2)
        with mcol1:
            front_sprung_kg = st.number_input("Front Sprung [kg]", 200.0, 2000.0,
                float(st.session_state['front_sprung_kg']), 10.0, key="front_sprung_kg")
            front_unsprung_axle_kg = st.number_input("Front Unsprung (Axle) [kg]", 20.0, 400.0,
                float(st.session_state['front_unsprung_axle_kg']), 5.0, key="front_unsprung_axle_kg")
            passenger_kg = st.number_input("Passenger Weight [kg]", 0.0, 300.0,
                float(st.session_state['passenger_kg']), 5.0, key="passenger_kg")
        with mcol2:
            rear_sprung_kg = st.number_input("Rear Sprung [kg]", 200.0, 2000.0,
                float(st.session_state['rear_sprung_kg']), 10.0, key="rear_sprung_kg")
            rear_unsprung_axle_kg = st.number_input("Rear Unsprung (Axle) [kg]", 20.0, 400.0,
                float(st.session_state['rear_unsprung_axle_kg']), 5.0, key="rear_unsprung_axle_kg")

        total_mass_kg = front_sprung_kg + rear_sprung_kg + front_unsprung_axle_kg + rear_unsprung_axle_kg + passenger_kg
        st.metric("Total Mass [kg]", f"{total_mass_kg:.1f}")

        st.subheader("Hardpoint Coordinates Editor")
        st.caption("Edit in table or upload CSV. Download current values as CSV.")
        col_fp, col_rp = st.columns(2)
        with col_fp:
            st.markdown("**Front MacPherson**")
            front_hp_overrides = hardpoint_editor(default_front_cfg['hardpoints'], 'front')
        with col_rp:
            st.markdown("**Rear Multi-Link**")
            rear_hp_overrides = hardpoint_editor(default_rear_cfg['hardpoints'], 'rear')

        if front_hp_overrides or rear_hp_overrides:
            st.info(f"{len(front_hp_overrides) + len(rear_hp_overrides)} hardpoint(s) modified.")

    # ── Run ──
    run_clicked = st.sidebar.button("Run Full Analysis", type="primary", use_container_width=True)

    if run_clicked or 'results' not in st.session_state:
        with st.spinner("Running full analysis pipeline..."):
            try:
                # Convert ARB N/mm (wheel rate) -> roll stiffness Nm/rad
                try:
                    import yaml
                    with open(os.path.join(config_dir, 'vehicle.yaml'), 'r') as f:
                        _veh_cfg = yaml.safe_load(f)
                    tf = _veh_cfg['vehicle']['front_track_mm'] / 2000.0
                    tr = _veh_cfg['vehicle']['rear_track_mm'] / 2000.0
                except Exception:
                    tf = None
                    tr = None
                if tf is None or tr is None:
                    tf = 0.779
                    tr = 0.771
                k_arb_f_nm_per_rad = float(k_arb_f) * 1000.0 * (2 * tf) ** 2
                k_arb_r_nm_per_rad = float(k_arb_r) * 1000.0 * (2 * tr) ** 2

                # Persist to vehicle.yaml
                try:
                    import yaml
                    with open(os.path.join(config_dir, 'vehicle.yaml'), 'r') as f:
                        _veh_cfg = yaml.safe_load(f)
                    if 'vehicle' not in _veh_cfg:
                        _veh_cfg['vehicle'] = {}
                    _veh_cfg['vehicle']['k_arb_f_Nm_per_rad'] = k_arb_f_nm_per_rad
                    _veh_cfg['vehicle']['k_arb_r_Nm_per_rad'] = k_arb_r_nm_per_rad
                    _veh_cfg['vehicle']['front_unsprung_mass_per_wheel_kg'] = front_unsprung_axle_kg / 2.0
                    _veh_cfg['vehicle']['rear_unsprung_mass_per_wheel_kg'] = rear_unsprung_axle_kg / 2.0
                    _veh_cfg['vehicle']['front_sprung_mass_kg'] = front_sprung_kg
                    _veh_cfg['vehicle']['rear_sprung_mass_kg'] = rear_sprung_kg
                    _veh_cfg['vehicle']['passenger_mass_kg'] = passenger_kg
                    _veh_cfg['vehicle']['total_mass_kg'] = total_mass_kg
                    with open(os.path.join(config_dir, 'vehicle.yaml'), 'w') as f:
                        yaml.safe_dump(_veh_cfg, f, default_flow_style=False, allow_unicode=True)
                except Exception:
                    pass

                results = run_analysis_with_overrides(config_dir, road_class, speed_kmh,
                    bush_f, bush_r, spring_f, spring_r,
                    front_hp_overrides=front_hp_overrides, rear_hp_overrides=rear_hp_overrides,
                    k_arb_f=k_arb_f_nm_per_rad, k_arb_r=k_arb_r_nm_per_rad,
                    total_mass_kg=total_mass_kg,
                    front_unsprung_axle_kg=front_unsprung_axle_kg,
                    rear_unsprung_axle_kg=rear_unsprung_axle_kg)
                st.session_state['results'] = results
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                return

    if 'results' not in st.session_state:
        st.info("Click 'Run Full Analysis' in the sidebar to start.")
        return

    r = st.session_state['results']

    # ══════════════════════════════════
    # TAB: K&C
    # ══════════════════════════════════
    with tab_kc:
        st.subheader("Kinematic Analysis Results")

        # K&C plots
        col_f, col_r = st.columns(2)
        with col_f:
            st.plotly_chart(build_kc_plots(r['kc']['front'], 'Front'), use_container_width=True, key="kc_f")
        with col_r:
            st.plotly_chart(build_kc_plots(r['kc']['rear'], 'Rear'), use_container_width=True, key="kc_r")

        st.divider()
        st.subheader("Wheel Travel Position")
        travel_slider = st.slider("Wheel Travel Position", 0, 80, 40, 1,
            help="Select K&C index to overlay displaced position", key="travel_3d")

        st.subheader("2D Multi-View")
        v2d_f, v2d_r = st.columns(2)
        with v2d_f:
            st.plotly_chart(build_2d_views(
                r['config']['front']['hardpoints'], 'front',
                kc_results=r['kc']['front'], travel_idx=travel_slider,
            ), use_container_width=True, key="2d_f")
        with v2d_r:
            st.plotly_chart(build_2d_views(
                r['config']['rear']['hardpoints'], 'rear',
                kc_results=r['kc']['rear'], travel_idx=travel_slider,
            ), use_container_width=True, key="2d_r")

        st.divider()
        st.subheader("3D Suspension Geometry")
        col_3f, col_3r = st.columns(2)
        with col_3f:
            st.plotly_chart(build_3d_front(r['config']['front']['hardpoints'],
                r['kc']['front'], travel_slider), use_container_width=True, key="3d_f")
        with col_3r:
            st.plotly_chart(build_3d_rear(r['config']['rear']['hardpoints'],
                r['kc']['rear'], travel_slider), use_container_width=True, key="3d_r")

        st.divider()
        st.subheader("Component Lengths & Angles vs Wheel Travel")
        len_f, len_r = st.columns(2)
        with len_f:
            st.markdown("**Front**")
            df_len_f, fig_len_f = build_component_lengths_front(r['kc']['front'], r['config']['front']['hardpoints'])
            st.plotly_chart(fig_len_f, use_container_width=True, key="len_f_plot")
            with st.expander("Length Data Table"):
                st.dataframe(df_len_f.round(2), use_container_width=True, hide_index=True)
        with len_r:
            st.markdown("**Rear**")
            df_len_r, fig_len_r = build_component_lengths_rear(r['kc']['rear'], r['config']['rear']['hardpoints'])
            st.plotly_chart(fig_len_r, use_container_width=True, key="len_r_plot")
            with st.expander("Length Data Table"):
                st.dataframe(df_len_r.round(2), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Component Direction Summary (at static travel)")
        dir_f, dir_r = st.columns(2)
        with dir_f:
            st.markdown("**Front**")
            df_dir_f = build_direction_summary_front(r['kc']['front'], r['config']['front']['hardpoints'])
            st.dataframe(df_dir_f, use_container_width=True, hide_index=True)
        with dir_r:
            st.markdown("**Rear**")
            df_dir_r = build_direction_summary_rear(r['kc']['rear'], r['config']['rear']['hardpoints'])
            st.dataframe(df_dir_r, use_container_width=True, hide_index=True)

        # Static summary
        st.divider()
        st.subheader("Static Position Summary")
        fs, rs = r['kc_static']['front'], r['kc_static']['rear']
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Front**")
            st.write(f"- Motion Ratio: {fs.motion_ratio:.3f}")
            st.write(f"- Camber: {fs.camber_deg:.3f} deg | Toe: {fs.toe_deg:.3f} deg | Caster: {fs.caster_deg:.2f} deg")
            if fs.roll_center_height_mm is not None:
                st.write(f"- Roll Center Height: {fs.roll_center_height_mm:.1f} mm")
            st.write(f"- Scrub Radius: {fs.scrub_radius_mm:.1f} mm")
        with sc2:
            st.markdown("**Rear**")
            st.write(f"- Motion Ratio: {rs.motion_ratio:.3f}")
            st.write(f"- Camber: {rs.camber_deg:.3f} deg | Toe: {rs.toe_deg:.3f} deg")
            if rs.roll_center_height_mm is not None:
                st.write(f"- Roll Center Height: {rs.roll_center_height_mm:.1f} mm")
            if rs.anti_squat_pct is not None:
                st.write(f"- Anti-Squat: {rs.anti_squat_pct:.1f}%")

    # ══════════════════════════════════
    # TAB: Compliance (with K&C comparison)
    # ══════════════════════════════════
    with tab_compliance:
        st.subheader("Lateral Compliance")
        st.plotly_chart(build_compliance_plots(r['compliance']['front_lateral'], r['compliance']['rear_lateral']),
            use_container_width=True, key="comp_lat")

        st.divider()
        st.subheader("Effective Rates")
        st.plotly_chart(build_effective_rates_plot(r['effective_rates']['front'], r['effective_rates']['rear']),
            use_container_width=True, key="eff_rates")

        # Compliance summary
        st.subheader("Compliance Summary")
        fl, rl = r['compliance']['front_lateral'], r['compliance']['rear_lateral']
        comp_df = pd.DataFrame({
            'Metric': ['Lateral Stiffness [N/mm]', 'Camber Compliance [deg/kN]', 'Toe Compliance [deg/kN]'],
            'Front': [f"{fl.lateral_stiffness_N_per_mm:.1f}", f"{fl.camber_compliance_deg_per_kN:.3f}",
                      f"{fl.toe_compliance_deg_per_kN:.3f}"],
            'Rear': [f"{rl.lateral_stiffness_N_per_mm:.1f}", f"{rl.camber_compliance_deg_per_kN:.3f}",
                     f"{rl.toe_compliance_deg_per_kN:.3f}"],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # K&C comparison: kinematic-only vs with compliance
        st.divider()
        st.subheader("K&C Comparison: Kinematic vs Compliance-Corrected")
        st.caption("Solid = pure kinematic, Dashed = with bushing compliance effect on effective rates")

        # Generate compliance-shifted K&C approximation
        # Camber/toe shift by compliance * typical lateral force (1000N)
        F_ref = 1000.0  # reference force for comparison
        front_kc_comp = []
        rear_kc_comp = []

        # Create approximate compliance-corrected K&C by adding compliance offsets
        from copy import deepcopy
        for kc_pt in r['kc']['front']:
            pt = deepcopy(kc_pt)
            if pt.error is None:
                pt.camber_deg += fl.camber_compliance_deg_per_kN * (F_ref / 1000)
                pt.toe_deg += fl.toe_compliance_deg_per_kN * (F_ref / 1000)
                pt.track_change_mm += F_ref / fl.lateral_stiffness_N_per_mm if fl.lateral_stiffness_N_per_mm > 0 else 0
            front_kc_comp.append(pt)
        for kc_pt in r['kc']['rear']:
            pt = deepcopy(kc_pt)
            if pt.error is None:
                pt.camber_deg += rl.camber_compliance_deg_per_kN * (F_ref / 1000)
                pt.toe_deg += rl.toe_compliance_deg_per_kN * (F_ref / 1000)
                pt.track_change_mm += F_ref / rl.lateral_stiffness_N_per_mm if rl.lateral_stiffness_N_per_mm > 0 else 0
            rear_kc_comp.append(pt)

        cc1, cc2 = st.columns(2)
        with cc1:
            st.plotly_chart(build_kc_plots(r['kc']['front'], 'Front',
                kc_data_compare=front_kc_comp, compare_label=f'+{F_ref:.0f}N Lateral'),
                use_container_width=True, key="kc_comp_f")
        with cc2:
            st.plotly_chart(build_kc_plots(r['kc']['rear'], 'Rear',
                kc_data_compare=rear_kc_comp, compare_label=f'+{F_ref:.0f}N Lateral'),
                use_container_width=True, key="kc_comp_r")

    # ══════════════════════════════════
    # TAB: Analysis
    # ══════════════════════════════════
    with tab_analysis:
        st.caption("Interpretation guide")
        with st.expander("Analysis metrics explained / 분석 지표 설명"):
            st.markdown(
                "| Metric | Meaning (EN) | 의미 (KR) | Better |\n"
                "|---|---|---|---|\n"
                "| **Score** | Composite comfort index (internal scale) | 종합 승차감 지수(내부 기준) | Higher |\n"
                "| **Weighted RMS** | ISO 2631 Wk weighted RMS acceleration | ISO 2631 Wk 가중 RMS 가속도 | Lower |\n"
                "| **VDV** | Vibration Dose Value, sensitive to shocks/peaks | VDV, 충격/피크에 민감 | Lower |\n"
                "| **MTVV** | Maximum Transient Vibration Value, peak-seeking | MTVV, 순간 피크 강조 | Lower |\n"
                "| **Crest Factor** | Peak-to-RMS ratio, indicates impulsive events | 피크/RMS 비, 충격성 판단 | Lower |\n"
                "| **SEAT Factor** | Seat transmissibility ratio | 시트 전달률(작을수록 절연) | Lower |\n"
                "| **Comfort** | Qualitative class derived from ISO 2631 | ISO 2631 기반 정성 등급 | N/A |\n"
            )
        s = r['score']
        iso = r['iso2631']
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Score", f"{s['total_score']}/10")
        c2.metric("Weighted RMS", f"{iso.rms:.4f} m/s²")
        c3.metric("Grade", s['grade'])
        c4.metric("SEAT Factor", f"{r['seat_factor']['seat_factor']:.3f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("VDV", f"{iso.vdv:.4f}")
        c6.metric("MTVV", f"{iso.mtvv:.4f}")
        c7.metric("Crest Factor", f"{iso.crest_factor:.2f}")
        c8.metric("Comfort", iso.comfort_level)

        st.plotly_chart(build_radar_plot(s['sub_scores']), use_container_width=True, key="radar")

    # ══════════════════════════════════
    # TAB: Ride
    # ══════════════════════════════════
    with tab_ride:
        st.caption("Plot guide")
        with st.expander("Ride plots explained / Ride 그래프 설명"):
            st.markdown(
                "- **Time Domain**: Raw vs Wk-weighted acceleration over time.  \n"
                "  **시간영역**: 원가속도 vs Wk 가중 가속도 비교.\n"
                "- **PSD Analysis**: Frequency content of vibration (log scale).  \n"
                "  **PSD 분석**: 주파수별 진동 성분(로그 스케일).\n"
                "- **Band Energy**: ISO 2631 band RMS contributions by frequency band.  \n"
                "  **밴드 에너지**: ISO 2631 주파수 밴드별 RMS 기여도."
            )
        ct, cp = st.columns(2)
        with ct:
            st.subheader("Time Domain")
            st.plotly_chart(build_time_domain_plot(r['simulation'], r['iso2631']),
                use_container_width=True, key="ride_t")
        with cp:
            st.subheader("PSD Analysis")
            st.plotly_chart(build_psd_plot(r['iso2631']), use_container_width=True, key="ride_psd")

        st.divider()
        st.subheader("Band Energy")
        st.plotly_chart(build_band_energy_plot(r['iso2631']), use_container_width=True, key="ride_band")

    # ══════════════════════════════════
    # TAB: Event R&H
    # ══════════════════════════════════
    with tab_event:
        st.subheader("Event Road Simulation")
        st.caption("Simulate discrete events (bump, pothole, speed bump, expansion joint) and analyze R&H response.")

        ec1, ec2 = st.columns([1, 3])
        with ec1:
            event_type = st.selectbox("Event Type",
                ['Half-Sine Bump', 'Pothole', 'Trapezoidal Bump', 'Speed Bump', 'Expansion Joint'],
                key="event_type")
            evt_speed = st.number_input("Speed [km/h]", 5.0, 120.0, 30.0, 5.0, key="evt_speed")
            evt_height = st.number_input("Height [mm]", 5.0, 100.0, 30.0, 5.0, key="evt_height")
            evt_length = st.number_input("Length [mm]", 50.0, 5000.0, 300.0, 50.0, key="evt_length")
            if event_type == 'Expansion Joint':
                evt_gap = st.number_input("Gap [mm]", 5.0, 100.0, 30.0, 5.0, key="evt_gap")
                evt_step = st.number_input("Step [mm]", 1.0, 50.0, 10.0, 1.0, key="evt_step")
            run_event = st.button("Run Event Simulation", type="primary", key="run_evt")

        with ec2:
            if run_event:
                evt_params = {'speed_kmh': evt_speed, 'height_mm': evt_height, 'length_mm': evt_length}
                if event_type == 'Expansion Joint':
                    evt_params['gap_mm'] = evt_gap
                    evt_params['step_mm'] = evt_step

                with st.spinner("Running event simulation..."):
                    try:
                        evt_road, evt_sim, evt_iso = run_event_simulation(
                            config_dir, r['effective_rates']['front'], r['effective_rates']['rear'],
                            r['config']['vehicle'], event_type, evt_params)
                        st.session_state['event_results'] = (evt_road, evt_sim, evt_iso, event_type, evt_params)
                    except Exception as e:
                        st.error(f"Event simulation failed: {e}")

            if 'event_results' in st.session_state:
                evt_road, evt_sim, evt_iso, etype, eparams = st.session_state['event_results']

                # Key metrics
                em1, em2, em3, em4 = st.columns(4)
                em1.metric("Peak Accel", f"{evt_iso.peak:.3f} m/s²")
                em2.metric("RMS", f"{evt_iso.rms:.4f} m/s²")
                em3.metric("VDV", f"{evt_iso.vdv:.4f}")
                em4.metric("Crest Factor", f"{evt_iso.crest_factor:.2f}")

                if evt_sim.susp_deflection is not None:
                    em5, em6, em7, em8 = st.columns(4)
                    em5.metric("Max Susp Defl (FL)", f"{np.max(np.abs(evt_sim.susp_deflection[0]))*1000:.1f} mm")
                    em6.metric("Max Tire Defl (FL)",
                        f"{np.max(np.abs(evt_sim.tire_deflection[0]))*1000:.1f} mm" if evt_sim.tire_deflection is not None else "N/A")
                    em7.metric("Max Pitch", f"{np.max(np.abs(np.degrees(evt_sim.theta))):.3f} deg")
                    em8.metric("Max Roll", f"{np.max(np.abs(np.degrees(evt_sim.phi))):.4f} deg")

                st.plotly_chart(build_event_results(evt_road, evt_sim, evt_iso),
                    use_container_width=True, key="evt_plot")
            else:
                st.info("Configure event parameters and click 'Run Event Simulation'.")


def run_dashboard(config_dir='config'):
    main()

if __name__ == '__main__':
    main()
