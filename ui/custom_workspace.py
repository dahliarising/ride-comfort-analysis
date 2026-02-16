"""
Custom Workspace — 사용자 정의 그래프/표 작성 공간
- 분석 결과에서 원하는 데이터를 선택하여 차트 생성
- 피벗 테이블 형태로 데이터 비교
- 제목, 축, 간격 등 자유 커스터마이징
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _extract_available_series(R):
    """분석 결과에서 플로팅 가능한 시계열/스칼라 데이터 목록 추출"""
    if R is None:
        return {}, {}

    sim = R['simulation']
    iso = R['iso2631']
    road = R['road']
    veh = R['config']['vehicle']['vehicle']
    feff = R['effective_rates']['front']
    reff = R['effective_rates']['rear']
    fkc = R['kc']['front']
    rkc = R['kc']['rear']

    ok_f = [x for x in fkc if x.error is None]
    ok_r = [x for x in rkc if x.error is None]

    # ── Time-series (x=time) ──
    time_series = {}
    t = sim.time_s

    time_series['CG Vertical Accel [m/s²]'] = (t, sim.accel_cg_z)
    time_series['Wk Weighted Accel [m/s²]'] = (t, iso.weighted_accel)
    time_series['Seat Accel [m/s²]'] = (t, sim.accel_seat_z)
    time_series['Floor Accel [m/s²]'] = (t, sim.accel_floor_z)
    time_series['Bounce z_s [mm]'] = (t, sim.z_s * 1000)
    time_series['Pitch θ [deg]'] = (t, np.degrees(sim.theta))
    time_series['Roll φ [deg]'] = (t, np.degrees(sim.phi))
    time_series['Bounce Velocity [m/s]'] = (t, sim.zd_s)
    time_series['Pitch Velocity [rad/s]'] = (t, sim.thetad)
    time_series['Roll Velocity [rad/s]'] = (t, sim.phid)

    for i, label in enumerate(['FL', 'FR', 'RL', 'RR']):
        time_series[f'Unsprung z_{label} [mm]'] = (t, sim.z_u[i] * 1000)
        time_series[f'Unsprung Vel {label} [m/s]'] = (t, sim.zd_u[i])
        if sim.susp_deflection is not None:
            time_series[f'Susp Deflection {label} [mm]'] = (t, sim.susp_deflection[i] * 1000)
        if sim.tire_deflection is not None:
            time_series[f'Tire Deflection {label} [mm]'] = (t, sim.tire_deflection[i] * 1000)

    time_series['Road Elevation [mm]'] = (road.time_s, road.elevation_m * 1000)

    if iso.freq_hz is not None:
        time_series['PSD Weighted [(m/s²)²/Hz] vs Freq'] = (iso.freq_hz, iso.psd_weighted)
        time_series['PSD Unweighted [(m/s²)²/Hz] vs Freq'] = (iso.freq_hz, iso.psd_unweighted)

    # ── K&C series (x=travel) ──
    if ok_f:
        tr_f = [x.wheel_travel_mm for x in ok_f]
        time_series['Front Camber [deg] vs Travel'] = (tr_f, [x.camber_deg for x in ok_f])
        time_series['Front Toe [deg] vs Travel'] = (tr_f, [x.toe_deg for x in ok_f])
        time_series['Front MR vs Travel'] = (tr_f, [x.motion_ratio for x in ok_f])
        time_series['Front Track Change [mm] vs Travel'] = (tr_f, [x.track_change_mm for x in ok_f])
    if ok_r:
        tr_r = [x.wheel_travel_mm for x in ok_r]
        time_series['Rear Camber [deg] vs Travel'] = (tr_r, [x.camber_deg for x in ok_r])
        time_series['Rear Toe [deg] vs Travel'] = (tr_r, [x.toe_deg for x in ok_r])
        time_series['Rear MR vs Travel'] = (tr_r, [x.motion_ratio for x in ok_r])
        time_series['Rear Track Change [mm] vs Travel'] = (tr_r, [x.track_change_mm for x in ok_r])

    # Compliance
    fl = R['compliance']['front_lateral']
    rl = R['compliance']['rear_lateral']
    time_series['Front Lat Deflection [mm] vs Force'] = (fl.forces_N, fl.lateral_deflection_mm)
    time_series['Front Camber Compl [deg] vs Force'] = (fl.forces_N, fl.camber_compliance_deg)
    time_series['Front Toe Compl [deg] vs Force'] = (fl.forces_N, fl.toe_compliance_deg)
    time_series['Rear Lat Deflection [mm] vs Force'] = (rl.forces_N, rl.lateral_deflection_mm)
    time_series['Rear Camber Compl [deg] vs Force'] = (rl.forces_N, rl.camber_compliance_deg)
    time_series['Rear Toe Compl [deg] vs Force'] = (rl.forces_N, rl.toe_compliance_deg)

    # ── Scalar values (for table / bar chart) ──
    m_u_f = veh.get('front_unsprung_mass_per_wheel_kg', 42)
    m_u_r = veh.get('rear_unsprung_mass_per_wheel_kg', 45)
    a = veh['cg_to_front_axle_mm'] / 1000.0
    b = veh['cg_to_rear_axle_mm'] / 1000.0
    L = a + b
    m_s = veh['total_mass_kg'] - (m_u_f * 2 + m_u_r * 2)
    k_f = feff['effective_wheel_rate_with_bush_N_per_mm'] * 1000
    k_r = reff['effective_wheel_rate_with_bush_N_per_mm'] * 1000
    c_f = (feff['effective_damping_comp_Ns_per_mm'] + feff['effective_damping_reb_Ns_per_mm']) / 2 * 1000
    c_r = (reff['effective_damping_comp_Ns_per_mm'] + reff['effective_damping_reb_Ns_per_mm']) / 2 * 1000
    m_cf = m_s * b / L / 2
    m_cr = m_s * a / L / 2

    scalars = {
        # Vehicle
        'Total Mass [kg]': veh['total_mass_kg'],
        'Sprung Mass [kg]': m_s,
        'Front Unsprung/wheel [kg]': m_u_f,
        'Rear Unsprung/wheel [kg]': m_u_r,
        'Wheelbase [mm]': veh['wheelbase_mm'],
        'Front Track [mm]': veh['front_track_mm'],
        'Rear Track [mm]': veh['rear_track_mm'],
        'CG→Front [mm]': veh['cg_to_front_axle_mm'],
        'CG→Rear [mm]': veh['cg_to_rear_axle_mm'],
        'Weight Dist Front [%]': b / L * 100,
        # Spring / Damper
        'Front Spring Rate [N/mm]': R['config']['front']['spring']['rate_N_per_mm'],
        'Rear Spring Rate [N/mm]': R['config']['rear']['spring']['rate_N_per_mm'],
        'Front MR (static)': feff['motion_ratio'],
        'Rear MR (static)': reff['motion_ratio'],
        'Front Eff Spring Rate [N/mm]': feff['effective_spring_rate_N_per_mm'],
        'Rear Eff Spring Rate [N/mm]': reff['effective_spring_rate_N_per_mm'],
        'Front Eff Wheel Rate (w/ Bush) [N/mm]': feff['effective_wheel_rate_with_bush_N_per_mm'],
        'Rear Eff Wheel Rate (w/ Bush) [N/mm]': reff['effective_wheel_rate_with_bush_N_per_mm'],
        'Front Bush Reduction [%]': feff['bush_reduction_pct'],
        'Rear Bush Reduction [%]': reff['bush_reduction_pct'],
        'Front Eff Damp Comp [Ns/mm]': feff['effective_damping_comp_Ns_per_mm'],
        'Front Eff Damp Reb [Ns/mm]': feff['effective_damping_reb_Ns_per_mm'],
        'Rear Eff Damp Comp [Ns/mm]': reff['effective_damping_comp_Ns_per_mm'],
        'Rear Eff Damp Reb [Ns/mm]': reff['effective_damping_reb_Ns_per_mm'],
        # Dynamics
        'Front Corner Mass [kg]': m_cf,
        'Rear Corner Mass [kg]': m_cr,
        'Front Ride Freq [Hz]': np.sqrt(k_f / m_cf) / (2 * np.pi),
        'Rear Ride Freq [Hz]': np.sqrt(k_r / m_cr) / (2 * np.pi),
        'Front Damping Ratio': c_f / (2 * np.sqrt(k_f * m_cf)),
        'Rear Damping Ratio': c_r / (2 * np.sqrt(k_r * m_cr)),
        # ISO 2631
        'Wk RMS [m/s²]': iso.rms,
        'VDV [m/s^1.75]': iso.vdv,
        'MTVV [m/s²]': iso.mtvv,
        'Peak [m/s²]': iso.peak,
        'Crest Factor': iso.crest_factor,
        'SEAT Factor': R['seat_factor']['seat_factor'],
        # Score
        'Total Score': R['score']['total_score'],
        'Sub: RMS': R['score']['sub_scores'].get('rms', 0),
        'Sub: VDV': R['score']['sub_scores'].get('vdv', 0),
        'Sub: Peak': R['score']['sub_scores'].get('peak', 0),
        'Sub: Primary Ride': R['score']['sub_scores'].get('primary_ride', 0),
        'Sub: Secondary Ride': R['score']['sub_scores'].get('secondary_ride', 0),
    }

    # Band RMS
    if iso.band_rms:
        for name, val in iso.band_rms.items():
            scalars[f'Band RMS {name}'] = val

    return time_series, scalars


def render_custom_workspace(R):
    """Custom Workspace 메인 렌더"""

    st.markdown("""<div style="background:linear-gradient(135deg,rgba(99,102,241,0.12) 0%,rgba(59,130,246,0.08) 100%);
        backdrop-filter:blur(20px);border:1px solid rgba(99,102,241,0.2);border-radius:16px;padding:1.2rem 1.5rem;margin-bottom:1rem;">
        <h2 style="background:linear-gradient(135deg,#818cf8,#60a5fa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;">
        Custom Workspace</h2>
        <p style="color:rgba(148,163,184,0.9);font-size:0.82rem;margin:0.3rem 0 0 0;">
        분석 결과를 자유롭게 선택하여 차트와 표를 만들 수 있습니다. 제목, 축, 스타일 모두 수정 가능합니다.</p>
    </div>""", unsafe_allow_html=True)

    if R is None:
        st.warning("Run Full Analysis를 먼저 실행하세요.")
        return

    time_series, scalars = _extract_available_series(R)
    ts_keys = sorted(time_series.keys())
    sc_keys = sorted(scalars.keys())

    # ── Session state for charts ──
    if 'cw_charts' not in st.session_state:
        st.session_state['cw_charts'] = []

    # ═══════════════════════════════════════
    # Section 1: Quick Data Table (Pivot-like)
    # ═══════════════════════════════════════
    st.markdown('<div style="color:#a5b4fc;font-size:1.05rem;font-weight:600;padding-bottom:0.3rem;border-bottom:2px solid rgba(99,102,241,0.2);margin:1rem 0 0.8rem 0;">Data Table</div>', unsafe_allow_html=True)

    sel_scalars = st.multiselect("Select values to display", sc_keys,
        default=[k for k in ['Total Score', 'Wk RMS [m/s²]', 'Front Ride Freq [Hz]', 'Rear Ride Freq [Hz]',
                             'Front Damping Ratio', 'Rear Damping Ratio', 'SEAT Factor'] if k in sc_keys],
        key="cw_sc_sel")

    if sel_scalars:
        tc1, tc2 = st.columns([3, 1])
        with tc2:
            tbl_title = st.text_input("Table Title", "Analysis Summary", key="cw_tbl_title")
            num_fmt = st.selectbox("Number Format", ['.4f', '.3f', '.2f', '.1f', '.0f', '.6f'], index=1, key="cw_fmt")

        with tc1:
            if tbl_title:
                st.markdown(f'<p style="color:#e2e8f0;font-weight:600;font-size:0.95rem;margin-bottom:0.3rem;">{tbl_title}</p>', unsafe_allow_html=True)

            rows = []
            for k in sel_scalars:
                v = scalars[k]
                rows.append({'Parameter': k, 'Value': f'{v:{num_fmt}}'})
            df_tbl = pd.DataFrame(rows)
            st.dataframe(df_tbl, use_container_width=True, hide_index=True,
                column_config={'Parameter': st.column_config.TextColumn('Parameter', width='large'),
                               'Value': st.column_config.TextColumn('Value', width='medium')})

    # ── Front vs Rear comparison table ──
    with st.expander("Front vs Rear Comparison Table", expanded=False):
        compare_cats = st.multiselect("Select parameters to compare", [k for k in sc_keys if 'Front' in k],
            default=[k for k in sc_keys if 'Front' in k and ('Freq' in k or 'Damping' in k or 'Wheel Rate' in k)],
            key="cw_comp_sel")
        if compare_cats:
            comp_rows = []
            for fk in compare_cats:
                rk = fk.replace('Front', 'Rear')
                fv = scalars.get(fk, 0)
                rv = scalars.get(rk, 0)
                diff = rv - fv if isinstance(fv, (int, float)) and isinstance(rv, (int, float)) else 0
                param_name = fk.replace('Front ', '').strip()
                comp_rows.append({'Parameter': param_name, 'Front': f'{fv:.4f}', 'Rear': f'{rv:.4f}', 'Diff (R-F)': f'{diff:+.4f}'})
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════
    # Section 2: Custom Chart Builder
    # ═══════════════════════════════════════
    st.markdown('<div style="color:#a5b4fc;font-size:1.05rem;font-weight:600;padding-bottom:0.3rem;border-bottom:2px solid rgba(99,102,241,0.2);margin:1.5rem 0 0.8rem 0;">Custom Chart Builder</div>', unsafe_allow_html=True)

    # Chart config
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        chart_type = st.selectbox("Chart Type", ['Line', 'Scatter', 'Bar (Scalars)', 'Overlay (Multi-Y)'], key="cw_ctype")
    with cc2:
        chart_title = st.text_input("Chart Title", "Custom Chart", key="cw_ctitle")

    if chart_type in ['Line', 'Scatter', 'Overlay (Multi-Y)']:
        selected_series = st.multiselect("Select data series", ts_keys,
            default=[], key="cw_series", max_selections=8)

        if selected_series:
            # Axis config
            ac1, ac2, ac3, ac4 = st.columns(4)
            with ac1:
                x_label = st.text_input("X-axis Label", "auto", key="cw_xl")
            with ac2:
                y_label = st.text_input("Y-axis Label", "auto", key="cw_yl")
            with ac3:
                x_log = st.checkbox("X Log Scale", key="cw_xlog")
            with ac4:
                y_log = st.checkbox("Y Log Scale", key="cw_ylog")

            ar1, ar2, ar3, ar4 = st.columns(4)
            with ar1:
                x_min = st.text_input("X Min", "", key="cw_xmin")
            with ar2:
                x_max = st.text_input("X Max", "", key="cw_xmax")
            with ar3:
                y_min = st.text_input("Y Min", "", key="cw_ymin")
            with ar4:
                y_max = st.text_input("Y Max", "", key="cw_ymax")

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                line_width = st.slider("Line Width", 0.5, 5.0, 2.0, 0.5, key="cw_lw")
            with sc2:
                chart_height = st.slider("Chart Height", 250, 900, 450, 50, key="cw_ch")
            with sc3:
                show_grid = st.checkbox("Show Grid", True, key="cw_grid")

            # Color palette
            palette = ['#60a5fa', '#f87171', '#34d399', '#fbbf24', '#a78bfa', '#fb923c', '#818cf8', '#f472b6']

            # Build chart
            if chart_type == 'Overlay (Multi-Y)' and len(selected_series) >= 2:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                for i, name in enumerate(selected_series):
                    x, y = time_series[name]
                    x = np.asarray(x); y = np.asarray(y)
                    secondary = (i >= 1)
                    mode = 'lines' if chart_type != 'Scatter' else 'markers'
                    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode=mode,
                        line=dict(color=palette[i % len(palette)], width=line_width)),
                        secondary_y=secondary)
                if y_label != 'auto':
                    fig.update_yaxes(title_text=y_label, secondary_y=False)
                    fig.update_yaxes(title_text=y_label + ' (2)', secondary_y=True)
            else:
                fig = go.Figure()
                for i, name in enumerate(selected_series):
                    x, y = time_series[name]
                    x = np.asarray(x); y = np.asarray(y)
                    mode = 'lines' if chart_type == 'Line' else 'markers'
                    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode=mode,
                        line=dict(color=palette[i % len(palette)], width=line_width),
                        marker=dict(color=palette[i % len(palette)], size=4)))

            # Apply styling
            layout_kw = dict(
                title=dict(text=chart_title, font=dict(color='#e2e8f0', size=14)),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(15,23,42,0.5)',
                font=dict(color='#cbd5e1', family='Inter, sans-serif', size=11),
                legend=dict(bgcolor='rgba(30,41,59,0.6)', bordercolor='rgba(99,102,241,0.15)', font=dict(size=10)),
                margin=dict(l=60, r=30, t=50, b=50),
                height=chart_height,
            )

            # Axis config
            xaxis_kw = {}
            yaxis_kw = {}
            grid_color = 'rgba(99,102,241,0.1)' if show_grid else 'rgba(0,0,0,0)'

            if x_label and x_label != 'auto':
                xaxis_kw['title'] = x_label
            if y_label and y_label != 'auto':
                yaxis_kw['title'] = y_label
            if x_log:
                xaxis_kw['type'] = 'log'
            if y_log:
                yaxis_kw['type'] = 'log'

            x_range = None
            y_range = None
            try:
                if x_min and x_max:
                    x_range = [float(x_min), float(x_max)]
                if y_min and y_max:
                    y_range = [float(y_min), float(y_max)]
            except ValueError:
                pass
            if x_range:
                xaxis_kw['range'] = x_range
            if y_range:
                yaxis_kw['range'] = y_range

            xaxis_kw['gridcolor'] = grid_color
            xaxis_kw['zerolinecolor'] = 'rgba(99,102,241,0.15)'
            yaxis_kw['gridcolor'] = grid_color
            yaxis_kw['zerolinecolor'] = 'rgba(99,102,241,0.15)'

            layout_kw['xaxis'] = xaxis_kw
            layout_kw['yaxis'] = yaxis_kw

            fig.update_layout(**layout_kw)
            st.plotly_chart(fig, use_container_width=True, key="cw_main_chart")

            # Export data
            with st.expander("Export Data", expanded=False):
                export_rows = {}
                max_len = 0
                for name in selected_series:
                    x, y = time_series[name]
                    x = np.asarray(x); y = np.asarray(y)
                    export_rows[f'{name}_X'] = x
                    export_rows[f'{name}_Y'] = y
                    max_len = max(max_len, len(x))
                # Pad shorter arrays
                padded = {}
                for k, v in export_rows.items():
                    arr = np.full(max_len, np.nan)
                    arr[:len(v)] = v
                    padded[k] = arr
                df_export = pd.DataFrame(padded)
                st.dataframe(df_export.head(100), use_container_width=True, hide_index=True)
                csv = df_export.to_csv(index=False)
                st.download_button("Download CSV", csv, "custom_chart_data.csv", "text/csv", key="cw_dl")

    elif chart_type == 'Bar (Scalars)':
        sel_bar = st.multiselect("Select scalar values", sc_keys, default=[], key="cw_bar_sel", max_selections=20)

        if sel_bar:
            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                bar_orient = st.selectbox("Orientation", ['Vertical', 'Horizontal'], key="cw_borient")
            with bc2:
                chart_height = st.slider("Chart Height", 250, 900, 450, 50, key="cw_bh")
            with bc3:
                bar_color = st.color_picker("Bar Color", '#818cf8', key="cw_bcol")

            names = [k.split('[')[0].strip() if '[' in k else k for k in sel_bar]
            vals = [scalars[k] for k in sel_bar]

            fig = go.Figure()
            if bar_orient == 'Vertical':
                fig.add_trace(go.Bar(x=names, y=vals, marker_color=bar_color,
                    text=[f'{v:.3f}' for v in vals], textposition='outside', textfont=dict(color='#cbd5e1', size=10)))
            else:
                fig.add_trace(go.Bar(y=names, x=vals, marker_color=bar_color, orientation='h',
                    text=[f'{v:.3f}' for v in vals], textposition='outside', textfont=dict(color='#cbd5e1', size=10)))

            fig.update_layout(
                title=dict(text=chart_title, font=dict(color='#e2e8f0', size=14)),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(15,23,42,0.5)',
                font=dict(color='#cbd5e1', family='Inter, sans-serif', size=11),
                margin=dict(l=60, r=30, t=50, b=50),
                height=chart_height,
                xaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'),
                yaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True, key="cw_bar_chart")

    # ═══════════════════════════════════════
    # Section 3: Quick Compare (Side-by-Side)
    # ═══════════════════════════════════════
    st.markdown('<div style="color:#a5b4fc;font-size:1.05rem;font-weight:600;padding-bottom:0.3rem;border-bottom:2px solid rgba(99,102,241,0.2);margin:1.5rem 0 0.8rem 0;">Quick Compare</div>', unsafe_allow_html=True)

    qc1, qc2 = st.columns(2)
    with qc1:
        left_series = st.selectbox("Left Chart", ['(none)'] + ts_keys, key="cw_left")
    with qc2:
        right_series = st.selectbox("Right Chart", ['(none)'] + ts_keys, key="cw_right")

    if left_series != '(none)' or right_series != '(none)':
        qcc1, qcc2 = st.columns(2)
        with qcc1:
            if left_series != '(none)':
                x, y = time_series[left_series]
                fig_l = go.Figure(go.Scatter(x=np.asarray(x), y=np.asarray(y), mode='lines',
                    line=dict(color='#60a5fa', width=2)))
                fig_l.update_layout(title=dict(text=left_series, font=dict(color='#e2e8f0', size=12)),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,23,42,0.5)',
                    font=dict(color='#cbd5e1', size=10), margin=dict(l=50, r=10, t=40, b=40), height=320,
                    xaxis=dict(gridcolor='rgba(99,102,241,0.1)'), yaxis=dict(gridcolor='rgba(99,102,241,0.1)'))
                st.plotly_chart(fig_l, use_container_width=True, key="cw_ql")
        with qcc2:
            if right_series != '(none)':
                x, y = time_series[right_series]
                fig_r = go.Figure(go.Scatter(x=np.asarray(x), y=np.asarray(y), mode='lines',
                    line=dict(color='#f87171', width=2)))
                fig_r.update_layout(title=dict(text=right_series, font=dict(color='#e2e8f0', size=12)),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,23,42,0.5)',
                    font=dict(color='#cbd5e1', size=10), margin=dict(l=50, r=10, t=40, b=40), height=320,
                    xaxis=dict(gridcolor='rgba(99,102,241,0.1)'), yaxis=dict(gridcolor='rgba(99,102,241,0.1)'))
                st.plotly_chart(fig_r, use_container_width=True, key="cw_qr")

    # ═══════════════════════════════════════
    # Section 4: Full Scalar Data Export
    # ═══════════════════════════════════════
    with st.expander("All Scalar Values (Full Export)", expanded=False):
        df_all = pd.DataFrame([{'Parameter': k, 'Value': f'{v:.6f}' if isinstance(v, float) else str(v)} for k, v in sorted(scalars.items())])
        st.dataframe(df_all, use_container_width=True, hide_index=True, height=400)
        csv_all = df_all.to_csv(index=False)
        st.download_button("Download All Scalars CSV", csv_all, "all_scalars.csv", "text/csv", key="cw_dl_all")
