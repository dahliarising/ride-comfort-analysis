"""
Theory & Verification Page
- A-to-Z 분석 과정을 단계별로 설명
- 원리, 공식, 실제 입력/결과를 매칭하여 검증 가능
- 발표자료 제작용
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Plotly Theme (dashboard.py와 동일) ──
_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(15,23,42,0.5)',
    font=dict(color='#cbd5e1', family='Inter, sans-serif', size=11),
    legend=dict(bgcolor='rgba(30,41,59,0.6)', bordercolor='rgba(99,102,241,0.15)', font=dict(size=10)),
    margin=dict(l=50, r=20, t=35, b=40),
)
_GRID = dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)')
C = {'primary': '#818cf8', 'front': '#60a5fa', 'rear': '#f87171', 'success': '#34d399',
     'warning': '#fbbf24', 'accent': '#a78bfa', 'danger': '#f87171'}

def _theme(fig, height=350):
    """Apply dark theme to figure including axis grid colors."""
    fig.update_layout(**_LAYOUT, height=height)
    fig.update_xaxes(**_GRID)
    fig.update_yaxes(**_GRID)
    return fig


def _card(html):
    st.markdown(f'<div style="background:rgba(30,41,59,0.6);backdrop-filter:blur(12px);border:1px solid rgba(99,102,241,0.15);border-radius:12px;padding:1.2rem 1.5rem;margin-bottom:1rem;box-shadow:0 4px 16px rgba(0,0,0,0.2);">{html}</div>', unsafe_allow_html=True)


def _step_header(num, title, subtitle=""):
    sub = f'<span style="color:#94a3b8;font-size:0.85rem;margin-left:0.5rem;">{subtitle}</span>' if subtitle else ''
    st.markdown(f'<div style="display:flex;align-items:center;gap:0.8rem;margin:2rem 0 1rem 0;">'
        f'<div style="background:linear-gradient(135deg,#6366f1,#8b5cf6);width:40px;height:40px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;color:white;font-size:1.1rem;flex-shrink:0;">{num}</div>'
        f'<div><span style="color:#e2e8f0;font-size:1.15rem;font-weight:600;">{title}</span>{sub}</div></div>', unsafe_allow_html=True)


def _val(label, value, unit=""):
    return f'<span style="color:#94a3b8;">{label}:</span> <b style="color:#e2e8f0;">{value}</b> <span style="color:#64748b;">{unit}</span>'


def _table_row(cells, header=False):
    tag = 'th' if header else 'td'
    bg = 'rgba(99,102,241,0.1)' if header else 'transparent'
    return '<tr>' + ''.join(f'<{tag} style="padding:0.4rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);background:{bg};color:#cbd5e1;text-align:center;font-size:0.85rem;">{c}</{tag}>' for c in cells) + '</tr>'


def render_theory_page(R):
    """메인 렌더 — R은 분석 결과 dict (dashboard의 st.session_state['results'])"""

    st.markdown("""<div style="background:linear-gradient(135deg,rgba(99,102,241,0.12) 0%,rgba(139,92,246,0.08) 50%,rgba(59,130,246,0.06) 100%);
        backdrop-filter:blur(20px);border:1px solid rgba(99,102,241,0.2);border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.5rem;">
        <h2 style="background:linear-gradient(135deg,#818cf8,#a78bfa,#60a5fa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;">
        Theory &amp; Verification Guide</h2>
        <p style="color:rgba(148,163,184,0.9);font-size:0.85rem;margin:0.3rem 0 0 0;">
        A-to-Z: 승차감 분석의 전체 과정을 단계별로 설명합니다. 실제 입력값과 계산 결과를 대조하여 검증할 수 있습니다.</p>
    </div>""", unsafe_allow_html=True)

    if R is None:
        st.warning("Run Full Analysis 먼저 실행 후 이 페이지를 확인하세요.")
        return

    veh = R['config']['vehicle']['vehicle']
    fcfg = R['config']['front']
    rcfg = R['config']['rear']
    feff = R['effective_rates']['front']
    reff = R['effective_rates']['rear']
    iso = R['iso2631']
    sim = R['simulation']
    score = R['score']
    road = R['road']

    # ────────────────────────────────────────────
    # STEP 1: Vehicle Configuration
    # ────────────────────────────────────────────
    _step_header(1, "Vehicle Configuration", "차량 제원 입력")

    col1, col2 = st.columns(2)
    with col1:
        _card(f"""<h4 style="color:#a5b4fc;margin:0 0 0.5rem 0;">Mass Properties</h4>
        <p>{_val('Total Mass', f'{veh["total_mass_kg"]:.1f}', 'kg')}</p>
        <p>{_val('Front Sprung', f'{veh.get("front_sprung_mass_kg", "—")}', 'kg')} &nbsp;|&nbsp;
           {_val('Rear Sprung', f'{veh.get("rear_sprung_mass_kg", "—")}', 'kg')}</p>
        <p>{_val('Front Unsprung/wheel', f'{veh.get("front_unsprung_mass_per_wheel_kg", 42):.1f}', 'kg')} &nbsp;|&nbsp;
           {_val('Rear Unsprung/wheel', f'{veh.get("rear_unsprung_mass_per_wheel_kg", 45):.1f}', 'kg')}</p>
        <p>{_val('Ixx (Roll)', f'{veh["Ixx_roll_kg_m2"]:.0f}', 'kg·m²')} &nbsp;|&nbsp;
           {_val('Iyy (Pitch)', f'{veh["Iyy_pitch_kg_m2"]:.0f}', 'kg·m²')}</p>""")

    with col2:
        _card(f"""<h4 style="color:#a5b4fc;margin:0 0 0.5rem 0;">Geometry</h4>
        <p>{_val('Wheelbase', f'{veh["wheelbase_mm"]:.1f}', 'mm')}</p>
        <p>{_val('Front Track', f'{veh["front_track_mm"]:.1f}', 'mm')} &nbsp;|&nbsp;
           {_val('Rear Track', f'{veh["rear_track_mm"]:.1f}', 'mm')}</p>
        <p>{_val('CG→Front Axle', f'{veh["cg_to_front_axle_mm"]:.1f}', 'mm')} &nbsp;|&nbsp;
           {_val('CG→Rear Axle', f'{veh["cg_to_rear_axle_mm"]:.1f}', 'mm')}</p>
        <p>{_val('CG Height', f'{veh.get("cg_height_mm", 550):.0f}', 'mm')}</p>""")

    st.markdown("**Principle:** 차량의 질량, 관성, 기하학적 파라미터는 동역학 모델의 기본 입력입니다.")
    st.latex(r"m_{total} = m_{sprung,f} + m_{sprung,r} + 2m_{unsprung,f} + 2m_{unsprung,r} + m_{passenger}")

    m_calc = (veh.get('front_sprung_mass_kg', 700) + veh.get('rear_sprung_mass_kg', 700)
              + 2*veh.get('front_unsprung_mass_per_wheel_kg', 42) + 2*veh.get('rear_unsprung_mass_per_wheel_kg', 45)
              + veh.get('passenger_mass_kg', 75))
    _card(f'<p style="color:#94a3b8;">Verification: {veh.get("front_sprung_mass_kg","—")} + {veh.get("rear_sprung_mass_kg","—")} '
          f'+ 2×{veh.get("front_unsprung_mass_per_wheel_kg",42)} + 2×{veh.get("rear_unsprung_mass_per_wheel_kg",45)} '
          f'+ {veh.get("passenger_mass_kg",75)} = <b style="color:#34d399;">{m_calc:.0f} kg</b></p>')

    a = veh['cg_to_front_axle_mm'] / 1000.0
    b = veh['cg_to_rear_axle_mm'] / 1000.0
    L = a + b
    wd_f = b / L * 100
    st.latex(r"\text{Weight Distribution (Front)} = \frac{b}{a+b} = \frac{%.3f}{%.3f} = %.1f\%%" % (b, L, wd_f))

    # ── Vehicle diagram ──
    fig_veh = go.Figure()
    fig_veh.add_shape(type='rect', x0=-a*1000, y0=0, x1=b*1000, y1=250, line=dict(color=C['primary'], width=2), fillcolor='rgba(99,102,241,0.1)')
    fig_veh.add_trace(go.Scatter(x=[0], y=[veh.get('cg_height_mm',550)/2], mode='markers+text', text=['CG'], textposition='top center',
        marker=dict(size=12, color=C['warning'], symbol='x'), textfont=dict(color=C['warning']), showlegend=False))
    for xp, label, color in [(-a*1000, 'Front Axle', C['front']), (b*1000, 'Rear Axle', C['rear'])]:
        fig_veh.add_trace(go.Scatter(x=[xp, xp], y=[-50, 300], mode='lines', line=dict(color=color, width=2, dash='dash'), showlegend=False))
        fig_veh.add_annotation(x=xp, y=310, text=label, showarrow=False, font=dict(color=color, size=11))
    fig_veh.add_annotation(x=0, y=-80, text=f'a={a*1000:.1f}mm', showarrow=False, font=dict(color='#94a3b8', size=10))
    fig_veh.add_annotation(x=b*500, y=-80, text=f'b={b*1000:.1f}mm', showarrow=False, font=dict(color='#94a3b8', size=10))
    _theme(fig_veh, 280); fig_veh.update_layout(showlegend=False, xaxis_title='X [mm]', yaxis_title='Z [mm]')
    fig_veh.update_yaxes(scaleanchor='x', scaleratio=1)
    st.plotly_chart(fig_veh, use_container_width=True, key="tv1")

    # ────────────────────────────────────────────
    # STEP 2: Suspension Geometry & K&C
    # ────────────────────────────────────────────
    _step_header(2, "Suspension Geometry & Kinematics", "서스펜션 기구학 해석")

    st.markdown("""
**Principle:** 서스펜션 기구학(Kinematics)은 하드포인트 좌표를 기반으로 휠 트래블에 따른 캠버, 토, 트랙 변화 및 **Motion Ratio**를 계산합니다.

- **Front: MacPherson Strut** — LCA(Lower Control Arm) + Strut + Tie Rod
- **Rear: Multi-Link 4-Arm** — Trailing + Upper + Lower Front + Lower Rear Arms
""")

    st.latex(r"\text{Motion Ratio (MR)} = \frac{\Delta x_{spring}}{\Delta z_{wheel}}")
    st.markdown("> Motion Ratio는 스프링 압축량 대비 휠 트래블 비율입니다. 스프링 레이트를 휠 레이트로 변환하는 핵심 파라미터입니다.")

    fkc = R['kc']['front']
    rkc = R['kc']['rear']
    fs = R['kc_static']['front']
    rs = R['kc_static']['rear']

    col1, col2 = st.columns(2)
    with col1:
        _card(f"""<h4 style="color:{C['front']};margin:0 0 0.3rem 0;">Front MacPherson — Static</h4>
        <p>{_val('Motion Ratio', f'{fs.motion_ratio:.4f}')}</p>
        <p>{_val('Camber', f'{fs.camber_deg:.3f}', '°')} &nbsp;|&nbsp; {_val('Toe', f'{fs.toe_deg:.3f}', '°')}</p>
        <p>{_val('Track Change', f'{fs.track_change_mm:.2f}', 'mm')}</p>
        <p>{_val('Converged', f'{sum(1 for x in fkc if x.error is None)}/81')}</p>""")
    with col2:
        _card(f"""<h4 style="color:{C['rear']};margin:0 0 0.3rem 0;">Rear Multi-Link — Static</h4>
        <p>{_val('Motion Ratio', f'{rs.motion_ratio:.4f}')}</p>
        <p>{_val('Camber', f'{rs.camber_deg:.3f}', '°')} &nbsp;|&nbsp; {_val('Toe', f'{rs.toe_deg:.3f}', '°')}</p>
        <p>{_val('Track Change', f'{rs.track_change_mm:.2f}', 'mm')}</p>
        <p>{_val('Converged', f'{sum(1 for x in rkc if x.error is None)}/81')}</p>""")

    # K&C curves
    ok_f = [x for x in fkc if x.error is None]
    ok_r = [x for x in rkc if x.error is None]
    if ok_f and ok_r:
        fig_kc = make_subplots(rows=1, cols=3, subplot_titles=['Camber vs Travel', 'Toe vs Travel', 'Motion Ratio vs Travel'])
        for data, name, color in [(ok_f, 'Front', C['front']), (ok_r, 'Rear', C['rear'])]:
            tr_arr = [x.wheel_travel_mm for x in data]
            fig_kc.add_trace(go.Scatter(x=tr_arr, y=[x.camber_deg for x in data], name=name, line=dict(color=color, width=2)), 1, 1)
            fig_kc.add_trace(go.Scatter(x=tr_arr, y=[x.toe_deg for x in data], name=name, showlegend=False, line=dict(color=color, width=2)), 1, 2)
            fig_kc.add_trace(go.Scatter(x=tr_arr, y=[x.motion_ratio for x in data], name=name, showlegend=False, line=dict(color=color, width=2)), 1, 3)
        for c in range(1,4):
            fig_kc.update_xaxes(title_text='Travel [mm]', row=1, col=c)
        fig_kc.update_yaxes(title_text='[deg]', row=1, col=1)
        fig_kc.update_yaxes(title_text='[deg]', row=1, col=2)
        fig_kc.update_yaxes(title_text='Ratio', row=1, col=3)
        _theme(fig_kc, 380)
        st.plotly_chart(fig_kc, use_container_width=True, key="tv2")

    # ────────────────────────────────────────────
    # STEP 3: Compliance (Bushing Effect)
    # ────────────────────────────────────────────
    _step_header(3, "Compliance Analysis", "부싱 컴플라이언스 해석")

    st.markdown("""
**Principle:** 서스펜션 부싱의 탄성 변형이 휠 센터에 미치는 영향을 6-DOF Compliance Matrix로 계산합니다.

각 부싱의 Local Compliance를 Jacobian 변환하여 휠 센터 기준으로 합산합니다:
""")
    st.latex(r"C_{wheel} = \sum_{i} J_i^T \cdot C_{local,i} \cdot J_i")
    st.markdown("""
여기서:
- $C_{local,i}$: i번째 부싱의 6×6 로컬 Compliance 매트릭스
- $J_i$: 부싱→휠센터 변환 Jacobian (레버 암 효과 반영)
""")

    fl = R['compliance']['front_lateral']
    rl = R['compliance']['rear_lateral']

    col1, col2 = st.columns(2)
    with col1:
        _card(f"""<h4 style="color:{C['front']};margin:0 0 0.3rem 0;">Front Compliance</h4>
        <p>{_val('Lateral Stiffness', f'{fl.lateral_stiffness_N_per_mm:.1f}', 'N/mm')}</p>
        <p>{_val('Camber Compliance', f'{fl.camber_compliance_deg_per_kN:.4f}', '°/kN')}</p>
        <p>{_val('Toe Compliance', f'{fl.toe_compliance_deg_per_kN:.4f}', '°/kN')}</p>""")
    with col2:
        _card(f"""<h4 style="color:{C['rear']};margin:0 0 0.3rem 0;">Rear Compliance</h4>
        <p>{_val('Lateral Stiffness', f'{rl.lateral_stiffness_N_per_mm:.1f}', 'N/mm')}</p>
        <p>{_val('Camber Compliance', f'{rl.camber_compliance_deg_per_kN:.4f}', '°/kN')}</p>
        <p>{_val('Toe Compliance', f'{rl.toe_compliance_deg_per_kN:.4f}', '°/kN')}</p>""")

    # Compliance plot
    fig_cl = make_subplots(rows=1, cols=2, subplot_titles=['Lateral Force → Y Deflection', 'Lateral Force → Toe'])
    for data, name, color in [(fl, 'Front', C['front']), (rl, 'Rear', C['rear'])]:
        fig_cl.add_trace(go.Scatter(x=data.forces_N, y=data.lateral_deflection_mm, name=name, line=dict(color=color, width=2)), 1, 1)
        fig_cl.add_trace(go.Scatter(x=data.forces_N, y=data.toe_compliance_deg, showlegend=False, name=name, line=dict(color=color, width=2)), 1, 2)
    fig_cl.update_xaxes(title_text='Force [N]', row=1, col=1); fig_cl.update_xaxes(title_text='Force [N]', row=1, col=2)
    fig_cl.update_yaxes(title_text='Deflection [mm]', row=1, col=1); fig_cl.update_yaxes(title_text='Toe [deg]', row=1, col=2)
    _theme(fig_cl, 350)
    st.plotly_chart(fig_cl, use_container_width=True, key="tv3")

    # ────────────────────────────────────────────
    # STEP 4: Effective Rates
    # ────────────────────────────────────────────
    _step_header(4, "Effective Suspension Rates", "등가 서스펜션 파라미터")

    st.markdown("""
**Principle:** 컴포넌트 레이트(스프링, 댐퍼)를 Motion Ratio와 부싱 Compliance를 거쳐 **휠 레이트**로 변환합니다.
이것이 실제 7-DOF 모델에 입력되는 등가 파라미터입니다.
""")

    st.markdown("#### Step 4-1: Spring Rate → Wheel Rate (Motion Ratio 적용)")
    st.latex(r"k_{wheel} = k_{spring} \times MR^2")

    f_spring = fcfg['spring']['rate_N_per_mm']
    r_spring = rcfg['spring']['rate_N_per_mm']
    f_mr = feff['motion_ratio']
    r_mr = reff['motion_ratio']

    tbl = '<table style="width:100%;border-collapse:collapse;">'
    tbl += _table_row(['Parameter', 'Front', 'Rear', 'Unit'], True)
    tbl += _table_row(['Spring Rate (k_spring)', f'{f_spring:.1f}', f'{r_spring:.1f}', 'N/mm'])
    tbl += _table_row(['Motion Ratio (MR)', f'{f_mr:.4f}', f'{r_mr:.4f}', '—'])
    tbl += _table_row(['MR²', f'{f_mr**2:.4f}', f'{r_mr**2:.4f}', '—'])
    tbl += _table_row([f'k_wheel = k_spring × MR²', f'{feff["effective_spring_rate_N_per_mm"]:.2f}', f'{reff["effective_spring_rate_N_per_mm"]:.2f}', 'N/mm'])
    tbl += '</table>'
    _card(tbl)

    st.markdown("#### Step 4-2: Bushing Compliance Correction (직렬 스프링)")
    st.latex(r"\frac{1}{k_{eff}} = \frac{1}{k_{wheel}} + \frac{1}{k_{bush,vertical}}")
    st.markdown("> 부싱은 스프링과 **직렬**로 연결되므로, 전체 유효 강성은 감소합니다.")

    tbl2 = '<table style="width:100%;border-collapse:collapse;">'
    tbl2 += _table_row(['Parameter', 'Front', 'Rear', 'Unit'], True)
    tbl2 += _table_row(['k_wheel (MR² 적용)', f'{feff["effective_spring_rate_N_per_mm"]:.2f}', f'{reff["effective_spring_rate_N_per_mm"]:.2f}', 'N/mm'])
    tbl2 += _table_row(['k_bush_vertical', f'{feff["bush_vertical_stiffness_N_per_mm"]:.1f}', f'{reff["bush_vertical_stiffness_N_per_mm"]:.1f}', 'N/mm'])
    tbl2 += _table_row([f'<b style="color:{C["success"]};">k_effective (with bush)</b>',
        f'<b style="color:{C["success"]};">{feff["effective_wheel_rate_with_bush_N_per_mm"]:.2f}</b>',
        f'<b style="color:{C["success"]};">{reff["effective_wheel_rate_with_bush_N_per_mm"]:.2f}</b>', 'N/mm'])
    tbl2 += _table_row(['Bush Reduction', f'{feff["bush_reduction_pct"]:.1f}%', f'{reff["bush_reduction_pct"]:.1f}%', ''])
    tbl2 += '</table>'
    _card(tbl2)

    st.markdown("#### Step 4-3: Damper Effective Rate")
    st.latex(r"c_{eff} = c_{damper} \times MR^2")

    tbl3 = '<table style="width:100%;border-collapse:collapse;">'
    tbl3 += _table_row(['Parameter', 'Front', 'Rear', 'Unit'], True)
    tbl3 += _table_row(['Comp Damping (component)', f'{fcfg["damper"]["compression_Ns_per_mm"]:.2f}', f'{rcfg["damper"]["compression_Ns_per_mm"]:.2f}', 'Ns/mm'])
    tbl3 += _table_row(['Reb Damping (component)', f'{fcfg["damper"]["rebound_Ns_per_mm"]:.2f}', f'{rcfg["damper"]["rebound_Ns_per_mm"]:.2f}', 'Ns/mm'])
    tbl3 += _table_row([f'Eff Comp (×MR²)', f'{feff["effective_damping_comp_Ns_per_mm"]:.3f}', f'{reff["effective_damping_comp_Ns_per_mm"]:.3f}', 'Ns/mm'])
    tbl3 += _table_row([f'Eff Reb (×MR²)', f'{feff["effective_damping_reb_Ns_per_mm"]:.3f}', f'{reff["effective_damping_reb_Ns_per_mm"]:.3f}', 'Ns/mm'])
    tbl3 += '</table>'
    _card(tbl3)

    # Bar chart comparison
    cats = ['Spring Rate', 'Wheel Rate\n(MR²)', 'Effective\n(+Bush)', 'Damping\nComp', 'Damping\nReb']
    fv = [f_spring, feff['effective_spring_rate_N_per_mm'], feff['effective_wheel_rate_with_bush_N_per_mm'],
          feff['effective_damping_comp_Ns_per_mm'], feff['effective_damping_reb_Ns_per_mm']]
    rv = [r_spring, reff['effective_spring_rate_N_per_mm'], reff['effective_wheel_rate_with_bush_N_per_mm'],
          reff['effective_damping_comp_Ns_per_mm'], reff['effective_damping_reb_Ns_per_mm']]
    fig_rates = go.Figure()
    fig_rates.add_trace(go.Bar(name='Front', x=cats, y=fv, marker_color=C['front']))
    fig_rates.add_trace(go.Bar(name='Rear', x=cats, y=rv, marker_color=C['rear']))
    _theme(fig_rates, 380); fig_rates.update_layout(barmode='group', yaxis_title='Value [N/mm or Ns/mm]')
    st.plotly_chart(fig_rates, use_container_width=True, key="tv4")

    # ────────────────────────────────────────────
    # STEP 5: Natural Frequency & Damping Ratio
    # ────────────────────────────────────────────
    _step_header(5, "Natural Frequency & Damping Ratio", "고유 진동수 및 감쇠비")

    st.markdown("""
**Principle:** 유효 파라미터에서 Quarter-Car 근사를 통해 각 축의 고유 진동수와 감쇠비를 산출합니다.
이 값은 승차감 튜닝의 가장 기본적인 지표입니다.
""")
    st.latex(r"f_n = \frac{1}{2\pi}\sqrt{\frac{k_{eff}}{m_{corner}}}")
    st.latex(r"\zeta = \frac{c_{eff}}{2\sqrt{k_{eff} \cdot m_{corner}}}")

    m_u_f = veh.get('front_unsprung_mass_per_wheel_kg', 42)
    m_u_r = veh.get('rear_unsprung_mass_per_wheel_kg', 45)
    m_s = veh['total_mass_kg'] - (m_u_f*2 + m_u_r*2)
    m_corner_f = m_s * b / L / 2
    m_corner_r = m_s * a / L / 2

    k_f = feff['effective_wheel_rate_with_bush_N_per_mm'] * 1000  # N/m
    k_r = reff['effective_wheel_rate_with_bush_N_per_mm'] * 1000
    c_f = (feff['effective_damping_comp_Ns_per_mm'] + feff['effective_damping_reb_Ns_per_mm']) / 2 * 1000
    c_r = (reff['effective_damping_comp_Ns_per_mm'] + reff['effective_damping_reb_Ns_per_mm']) / 2 * 1000

    fn_f = np.sqrt(k_f / m_corner_f) / (2 * np.pi)
    fn_r = np.sqrt(k_r / m_corner_r) / (2 * np.pi)
    zeta_f = c_f / (2 * np.sqrt(k_f * m_corner_f))
    zeta_r = c_r / (2 * np.sqrt(k_r * m_corner_r))

    # Wheel hop
    k_t_f = veh.get('front_tire_stiffness_N_per_mm', 200) * 1000
    k_t_r = veh.get('rear_tire_stiffness_N_per_mm', 200) * 1000
    fn_wh_f = np.sqrt((k_f + k_t_f) / m_u_f) / (2 * np.pi)
    fn_wh_r = np.sqrt((k_r + k_t_r) / m_u_r) / (2 * np.pi)

    tbl4 = '<table style="width:100%;border-collapse:collapse;">'
    tbl4 += _table_row(['Parameter', 'Front', 'Rear', 'Target', 'Unit'], True)
    tbl4 += _table_row(['Corner Sprung Mass (m_corner)', f'{m_corner_f:.1f}', f'{m_corner_r:.1f}', '—', 'kg'])
    tbl4 += _table_row(['k_eff', f'{k_f:.0f}', f'{k_r:.0f}', '—', 'N/m'])
    tbl4 += _table_row(['c_eff (avg comp/reb)', f'{c_f:.0f}', f'{c_r:.0f}', '—', 'Ns/m'])
    tbl4 += _table_row([f'<b>Ride Frequency (f_n)</b>', f'<b style="color:{C["front"]};">{fn_f:.2f}</b>', f'<b style="color:{C["rear"]};">{fn_r:.2f}</b>',
        '<span style="color:#34d399;">1.0–1.5</span>', 'Hz'])
    tbl4 += _table_row([f'<b>Damping Ratio (ζ)</b>', f'<b style="color:{C["front"]};">{zeta_f:.3f}</b>', f'<b style="color:{C["rear"]};">{zeta_r:.3f}</b>',
        '<span style="color:#34d399;">0.2–0.4</span>', '—'])
    tbl4 += _table_row(['Wheel Hop Freq', f'{fn_wh_f:.1f}', f'{fn_wh_r:.1f}', '10–15', 'Hz'])
    tbl4 += _table_row(['Freq Ratio (ride/hop)', f'{fn_f/fn_wh_f:.2f}', f'{fn_r/fn_wh_r:.2f}', '<0.15', '—'])
    tbl4 += '</table>'
    _card(tbl4)

    # Verification
    st.markdown("**Verification (Front):**")
    st.latex(r"f_{n,f} = \frac{1}{2\pi}\sqrt{\frac{%.0f}{%.1f}} = \frac{1}{2\pi} \times %.2f = %.2f \text{ Hz}" %
             (k_f, m_corner_f, np.sqrt(k_f / m_corner_f), fn_f))
    st.latex(r"\zeta_f = \frac{%.0f}{2\sqrt{%.0f \times %.1f}} = \frac{%.0f}{%.0f} = %.3f" %
             (c_f, k_f, m_corner_f, c_f, 2*np.sqrt(k_f*m_corner_f), zeta_f))

    # Target zone diagram
    fig_zone = go.Figure()
    fig_zone.add_shape(type='rect', x0=1.0, y0=0.2, x1=1.5, y1=0.4, fillcolor='rgba(52,211,153,0.15)', line=dict(color='rgba(52,211,153,0.5)', width=2))
    fig_zone.add_annotation(x=1.25, y=0.42, text='Target Zone', showarrow=False, font=dict(color=C['success'], size=11))
    fig_zone.add_trace(go.Scatter(x=[fn_f], y=[zeta_f], mode='markers+text', text=['Front'], textposition='top right',
        marker=dict(size=14, color=C['front'], symbol='circle'), textfont=dict(color=C['front']), name='Front'))
    fig_zone.add_trace(go.Scatter(x=[fn_r], y=[zeta_r], mode='markers+text', text=['Rear'], textposition='top right',
        marker=dict(size=14, color=C['rear'], symbol='circle'), textfont=dict(color=C['rear']), name='Rear'))
    fig_zone.update_layout(height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,23,42,0.5)',
        font=dict(color='#cbd5e1', family='Inter, sans-serif', size=11),
        legend=dict(bgcolor='rgba(30,41,59,0.6)', bordercolor='rgba(99,102,241,0.15)', font=dict(size=10)),
        margin=dict(l=50, r=20, t=35, b=40),
        xaxis=dict(title='Ride Frequency [Hz]', range=[0.5, 3.0], gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'),
        yaxis=dict(title='Damping Ratio ζ', range=[0.0, 0.6], gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.15)'))
    st.plotly_chart(fig_zone, use_container_width=True, key="tv5")

    # ────────────────────────────────────────────
    # STEP 6: Road Profile Generation
    # ────────────────────────────────────────────
    _step_header(6, "Road Profile (ISO 8608)", "노면 프로파일 생성")

    st.markdown(f"""
**Principle:** ISO 8608은 노면 거칠기를 PSD(Power Spectral Density)로 분류합니다.
FFT 기반으로 해당 PSD를 만족하는 랜덤 노면을 생성합니다.

- Road Class: **{road.road_class}**
- Speed: **{road.velocity_m_s*3.6:.0f} km/h** ({road.velocity_m_s:.1f} m/s)
- Duration: **{road.time_s[-1]:.1f} s**
- Points: **{len(road.time_s):,}**
""")

    st.latex(r"S(\Omega) = S(\Omega_0) \cdot \left(\frac{\Omega}{\Omega_0}\right)^{-2}")
    st.markdown(r"여기서 $\Omega$ = 공간 주파수 [cycle/m], $\Omega_0$ = 0.1 cycle/m")

    psd_ref = {'A': 1e-6, 'B': 4e-6, 'C': 16e-6, 'D': 64e-6, 'E': 256e-6}
    s0 = psd_ref.get(road.road_class.upper(), 4e-6)
    _card(f'<p>{_val("S(Ω₀) for Class " + road.road_class, f"{s0:.1e}", "m³/cycle")}</p>')

    # Road profile + PSD
    fig_road = make_subplots(rows=1, cols=2, subplot_titles=['Road Profile', 'Road PSD'])
    fig_road.add_trace(go.Scatter(x=road.time_s, y=road.elevation_m*1000, line=dict(color='#a16207', width=1), name='Elevation'), 1, 1)
    fig_road.update_xaxes(title_text='Time [s]', row=1, col=1); fig_road.update_yaxes(title_text='Elevation [mm]', row=1, col=1)

    # Compute road PSD
    from scipy import signal as sig
    nperseg = min(len(road.elevation_m), 4096)
    fr, Sr = sig.welch(road.elevation_m, fs=1.0/(road.time_s[1]-road.time_s[0]), nperseg=nperseg)
    m = fr > 0.1
    fig_road.add_trace(go.Scatter(x=fr[m], y=Sr[m], line=dict(color='#a16207', width=2), name='PSD'), 1, 2)
    fig_road.update_xaxes(title_text='Freq [Hz]', type='log', row=1, col=2); fig_road.update_yaxes(title_text='PSD [m²/Hz]', type='log', row=1, col=2)
    _theme(fig_road, 350)
    st.plotly_chart(fig_road, use_container_width=True, key="tv6")

    _card(f"""<p>{_val('RMS Elevation', f'{np.std(road.elevation_m)*1000:.2f}', 'mm')}</p>
    <p>{_val('Peak-to-Peak', f'{(np.max(road.elevation_m)-np.min(road.elevation_m))*1000:.2f}', 'mm')}</p>""")

    # ────────────────────────────────────────────
    # STEP 7: 7-DOF Full Car Model
    # ────────────────────────────────────────────
    _step_header(7, "7-DOF Full Car Model", "풀카 동역학 모델")

    st.markdown("""
**Principle:** 7자유도(DOF) 풀카 모델은 다음 상태변수를 사용합니다:

| DOF | Symbol | Description |
|-----|--------|-------------|
| 1 | $z_s$ | Sprung mass bounce (CG) |
| 2 | $\\theta$ | Pitch angle |
| 3 | $\\phi$ | Roll angle |
| 4–7 | $z_{u1}$–$z_{u4}$ | Unsprung mass bounce (FL, FR, RL, RR) |
""")

    st.markdown("**Equations of Motion — Sprung Mass:**")
    st.latex(r"m_s \ddot{z}_s = \sum_{i=1}^{4} F_{susp,i}")
    st.latex(r"I_{yy} \ddot{\theta} = \sum_{i=1}^{4} F_{susp,i} \cdot l_{pitch,i}")
    st.latex(r"I_{xx} \ddot{\phi} = \sum_{i=1}^{4} F_{susp,i} \cdot l_{roll,i} - M_{ARB,f} - M_{ARB,r}")

    st.markdown("**Equations of Motion — Unsprung Mass (each corner):**")
    st.latex(r"m_{u,i} \ddot{z}_{u,i} = -F_{susp,i} + F_{tire,i}")

    st.markdown("**Suspension Force:**")
    st.latex(r"F_{susp,i} = -k_{s,i}(z_{s,corner,i} - z_{u,i}) - c_{s,i}(\dot{z}_{s,corner,i} - \dot{z}_{u,i})")
    st.latex(r"z_{s,corner,i} = z_s + l_{pitch,i} \cdot \theta + l_{roll,i} \cdot \phi")

    st.markdown("**Tire Force:**")
    st.latex(r"F_{tire,i} = -k_{t,i}(z_{u,i} - z_{r,i}) - c_{t,i}\dot{z}_{u,i}")

    st.markdown("**ARB Moment:**")
    st.latex(r"M_{ARB} = k_{ARB} \cdot \phi_{axle}, \quad \phi_{axle} = \frac{z_{u,R} - z_{u,L}}{2 \cdot t}")

    # Model parameters table
    tbl5 = '<table style="width:100%;border-collapse:collapse;">'
    tbl5 += _table_row(['Parameter', 'FL', 'FR', 'RL', 'RR', 'Unit'], True)
    tbl5 += _table_row(['k_s', f'{k_f:.0f}', f'{k_f:.0f}', f'{k_r:.0f}', f'{k_r:.0f}', 'N/m'])
    tbl5 += _table_row(['c_s (avg)', f'{c_f:.0f}', f'{c_f:.0f}', f'{c_r:.0f}', f'{c_r:.0f}', 'Ns/m'])
    tbl5 += _table_row(['k_t', f'{k_t_f:.0f}', f'{k_t_f:.0f}', f'{k_t_r:.0f}', f'{k_t_r:.0f}', 'N/m'])
    tbl5 += _table_row(['m_u', f'{m_u_f:.0f}', f'{m_u_f:.0f}', f'{m_u_r:.0f}', f'{m_u_r:.0f}', 'kg'])
    tbl5 += _table_row(['l_pitch', f'{a:.3f}', f'{a:.3f}', f'{-b:.3f}', f'{-b:.3f}', 'm'])
    tf = veh['front_track_mm'] / 2000.0; tr = veh['rear_track_mm'] / 2000.0
    tbl5 += _table_row(['l_roll', f'{-tf:.3f}', f'{tf:.3f}', f'{-tr:.3f}', f'{tr:.3f}', 'm'])
    tbl5 += '</table>'
    _card(tbl5)

    _card(f"""<p>{_val('m_s (sprung)', f'{m_s:.1f}', 'kg')}</p>
    <p>{_val('Solver', 'RK45 (scipy solve_ivp)')} &nbsp;|&nbsp; {_val('max_step', '0.002 s')}</p>
    <p>{_val('k_ARB_f', f'{veh.get("k_arb_f_Nm_per_rad", 0):.1f}', 'Nm/rad')} &nbsp;|&nbsp;
       {_val('k_ARB_r', f'{veh.get("k_arb_r_Nm_per_rad", 0):.1f}', 'Nm/rad')}</p>""")

    # ── 7-DOF schematic ──
    fig_7dof = go.Figure()
    # Body
    fig_7dof.add_shape(type='rect', x0=-1.5, y0=1.5, x1=1.5, y1=2.0, fillcolor='rgba(99,102,241,0.2)', line=dict(color=C['primary'], width=2))
    fig_7dof.add_annotation(x=0, y=1.75, text=f'm_s={m_s:.0f}kg', showarrow=False, font=dict(color='#e2e8f0', size=11))
    # Wheels
    for xi, label, ku, mu in [(-1.2, 'FL', k_t_f, m_u_f), (-0.4, 'FR', k_t_f, m_u_f), (0.4, 'RL', k_t_r, m_u_r), (1.2, 'RR', k_t_r, m_u_r)]:
        fig_7dof.add_shape(type='rect', x0=xi-0.25, y0=0.8, x1=xi+0.25, y1=1.1, fillcolor='rgba(148,163,184,0.2)', line=dict(color='#94a3b8', width=1.5))
        fig_7dof.add_annotation(x=xi, y=0.95, text=f'{label}', showarrow=False, font=dict(color='#cbd5e1', size=9))
        # Spring/damper
        fig_7dof.add_trace(go.Scatter(x=[xi, xi], y=[1.1, 1.5], mode='lines', line=dict(color=C['success'], width=2, dash='dot'), showlegend=False))
        # Tire
        fig_7dof.add_trace(go.Scatter(x=[xi, xi], y=[0.3, 0.8], mode='lines', line=dict(color=C['warning'], width=2, dash='dot'), showlegend=False))
        fig_7dof.add_shape(type='line', x0=xi-0.3, y0=0.3, x1=xi+0.3, y1=0.3, line=dict(color='#a16207', width=3))
    # Labels
    fig_7dof.add_annotation(x=-1.8, y=1.3, text='k_s, c_s', showarrow=False, font=dict(color=C['success'], size=10))
    fig_7dof.add_annotation(x=-1.8, y=0.55, text='k_t, c_t', showarrow=False, font=dict(color=C['warning'], size=10))
    fig_7dof.add_annotation(x=-1.8, y=0.3, text='Road', showarrow=False, font=dict(color='#a16207', size=10))
    # DOF arrows
    fig_7dof.add_annotation(x=1.8, y=1.75, text='z_s ↕', showarrow=False, font=dict(color=C['primary'], size=10))
    fig_7dof.add_annotation(x=1.8, y=2.05, text='θ ↻ (pitch)', showarrow=False, font=dict(color=C['accent'], size=9))
    fig_7dof.add_annotation(x=1.8, y=2.2, text='φ ↻ (roll)', showarrow=False, font=dict(color=C['danger'], size=9))
    fig_7dof.update_layout(**_LAYOUT, height=320, showlegend=False)
    fig_7dof.update_xaxes(visible=False, range=[-2.5, 2.5])
    fig_7dof.update_yaxes(visible=False, range=[0, 2.5])
    st.plotly_chart(fig_7dof, use_container_width=True, key="tv7")

    # ────────────────────────────────────────────
    # STEP 8: Simulation Results
    # ────────────────────────────────────────────
    _step_header(8, "Time Domain Simulation", "시간 영역 시뮬레이션 결과")

    st.markdown("""
**Principle:** 7-DOF 운동방정식을 `scipy.integrate.solve_ivp` (RK45)로 수치 적분합니다.
Road input → Tire force → Suspension force → Body response 순서로 진동이 전달됩니다.
""")

    fig_sim = make_subplots(rows=2, cols=2, subplot_titles=[
        'CG Vertical Acceleration', 'Bounce / Pitch / Roll',
        'Suspension Deflection (FL vs RL)', 'Tire Deflection (FL vs RL)'],
        vertical_spacing=0.15, horizontal_spacing=0.08)
    t = sim.time_s
    fig_sim.add_trace(go.Scatter(x=t, y=sim.accel_cg_z, line=dict(color=C['front'], width=1), name='CG Accel'), 1, 1)
    fig_sim.add_trace(go.Scatter(x=t, y=sim.z_s*1000, line=dict(color=C['primary'], width=1.5), name='Bounce [mm]'), 1, 2)
    fig_sim.add_trace(go.Scatter(x=t, y=np.degrees(sim.theta), line=dict(color=C['danger'], width=1.5), name='Pitch [°]'), 1, 2)
    fig_sim.add_trace(go.Scatter(x=t, y=np.degrees(sim.phi), line=dict(color=C['success'], width=1.5), name='Roll [°]'), 1, 2)
    if sim.susp_deflection is not None:
        fig_sim.add_trace(go.Scatter(x=t, y=sim.susp_deflection[0]*1000, line=dict(color=C['front'], width=1.5), name='FL Susp'), 2, 1)
        fig_sim.add_trace(go.Scatter(x=t, y=sim.susp_deflection[2]*1000, line=dict(color=C['rear'], width=1.5, dash='dash'), name='RL Susp'), 2, 1)
    if sim.tire_deflection is not None:
        fig_sim.add_trace(go.Scatter(x=t, y=sim.tire_deflection[0]*1000, line=dict(color=C['front'], width=1.5), name='FL Tire'), 2, 2)
        fig_sim.add_trace(go.Scatter(x=t, y=sim.tire_deflection[2]*1000, line=dict(color=C['rear'], width=1.5, dash='dash'), name='RL Tire'), 2, 2)
    for i in range(1,3):
        for j in range(1,3):
            fig_sim.update_xaxes(title_text='Time [s]', row=i, col=j)
    fig_sim.update_yaxes(title_text='[m/s²]', row=1, col=1)
    _theme(fig_sim, 650)
    st.plotly_chart(fig_sim, use_container_width=True, key="tv8")

    _card(f"""<p>{_val('Peak CG Accel', f'{np.max(np.abs(sim.accel_cg_z)):.3f}', 'm/s²')}</p>
    <p>{_val('RMS CG Accel (raw)', f'{np.sqrt(np.mean(sim.accel_cg_z**2)):.4f}', 'm/s²')}</p>
    <p>{_val('Max Bounce', f'{np.max(np.abs(sim.z_s))*1000:.2f}', 'mm')} &nbsp;|&nbsp;
       {_val('Max Pitch', f'{np.max(np.abs(np.degrees(sim.theta))):.4f}', '°')} &nbsp;|&nbsp;
       {_val('Max Roll', f'{np.max(np.abs(np.degrees(sim.phi))):.4f}', '°')}</p>""")

    # ────────────────────────────────────────────
    # STEP 9: ISO 2631 Evaluation
    # ────────────────────────────────────────────
    _step_header(9, "ISO 2631-1 Evaluation", "주파수 가중 승차감 평가")

    st.markdown("""
**Principle:** ISO 2631-1은 인체의 진동 민감도를 반영하는 **주파수 가중 함수**를 정의합니다.

- **Wk Filter** (수직 방향): 4–12.5 Hz 대역에서 최대 감도 (인체 공진 주파수)
- 가중 후 가속도로 RMS, VDV, MTVV, Crest Factor를 산출합니다.
""")

    st.latex(r"a_{w,RMS} = \sqrt{\frac{1}{T}\int_0^T a_w^2(t)\,dt}")
    st.latex(r"VDV = \left(\int_0^T a_w^4(t)\,dt\right)^{1/4}")
    st.latex(r"MTVV = \max_{\tau} \left[\sqrt{\frac{1}{1s}\int_{\tau}^{\tau+1} a_w^2(t)\,dt}\right]")
    st.latex(r"\text{Crest Factor} = \frac{|a_w|_{peak}}{a_{w,RMS}}")

    # Time domain: raw vs weighted
    fig_wk = make_subplots(rows=1, cols=2, subplot_titles=['Raw vs Wk Weighted', 'Weighted PSD'])
    fig_wk.add_trace(go.Scatter(x=t, y=sim.accel_cg_z, line=dict(color='rgba(96,165,250,0.3)', width=1), name='Raw'), 1, 1)
    fig_wk.add_trace(go.Scatter(x=t, y=iso.weighted_accel, line=dict(color=C['primary'], width=1.5), name='Wk Weighted'), 1, 1)
    fig_wk.update_xaxes(title_text='Time [s]', row=1, col=1); fig_wk.update_yaxes(title_text='Accel [m/s²]', row=1, col=1)
    if iso.freq_hz is not None:
        m = iso.freq_hz <= 80
        fig_wk.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_unweighted[m], line=dict(color='rgba(96,165,250,0.3)', width=1.5), name='Unweighted PSD'), 1, 2)
        fig_wk.add_trace(go.Scatter(x=iso.freq_hz[m], y=iso.psd_weighted[m], line=dict(color=C['primary'], width=2), name='Weighted PSD'), 1, 2)
    fig_wk.update_xaxes(title_text='Freq [Hz]', type='log', row=1, col=2); fig_wk.update_yaxes(title_text='PSD [(m/s²)²/Hz]', type='log', row=1, col=2)
    _theme(fig_wk, 380)
    st.plotly_chart(fig_wk, use_container_width=True, key="tv9")

    tbl6 = '<table style="width:100%;border-collapse:collapse;">'
    tbl6 += _table_row(['Metric', 'Value', 'Unit', 'Meaning'], True)
    tbl6 += _table_row([f'<b style="color:{C["primary"]};">Wk RMS</b>', f'<b>{iso.rms:.4f}</b>', 'm/s²', f'{iso.comfort_level}'])
    tbl6 += _table_row(['VDV', f'{iso.vdv:.3f}', 'm/s^1.75', 'Cumulative vibration dose'])
    tbl6 += _table_row(['MTVV', f'{iso.mtvv:.4f}', 'm/s²', 'Max transient (1s window)'])
    tbl6 += _table_row(['Peak', f'{iso.peak:.3f}', 'm/s²', 'Maximum weighted acceleration'])
    tbl6 += _table_row(['Crest Factor', f'{iso.crest_factor:.2f}', '—', 'Peak / RMS ratio'])
    tbl6 += '</table>'
    _card(tbl6)

    st.markdown("**ISO 2631 Comfort Criteria:**")
    comfort_tbl = '<table style="width:100%;border-collapse:collapse;">'
    comfort_tbl += _table_row(['RMS Range [m/s²]', 'Comfort Level'], True)
    for thr, level in [(0.315, 'Not uncomfortable'), (0.63, 'A little uncomfortable'), (1.0, 'Fairly uncomfortable'),
                       (1.6, 'Uncomfortable'), (2.5, 'Very uncomfortable'), ('>', 'Extremely uncomfortable')]:
        hl = f' style="color:{C["success"]};font-weight:600;"' if isinstance(thr, float) and iso.rms < thr else ''
        if isinstance(thr, float):
            comfort_tbl += f'<tr><td style="padding:0.3rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);color:#cbd5e1;font-size:0.85rem;">&lt; {thr}</td><td{hl} style="padding:0.3rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);font-size:0.85rem;">{level}</td></tr>'
    comfort_tbl += '</table>'
    _card(comfort_tbl)

    # Band energy
    if iso.band_rms:
        st.markdown("**Band-wise RMS Energy:**")
        bands_tbl = '<table style="width:100%;border-collapse:collapse;">'
        bands_tbl += _table_row(['Band', 'RMS [m/s²]', 'Contribution'], True)
        total_band = sum(v**2 for v in iso.band_rms.values())
        for name, val in iso.band_rms.items():
            pct = (val**2 / total_band * 100) if total_band > 0 else 0
            bar = f'<div style="background:linear-gradient(90deg,rgba(129,140,248,0.3) {pct}%,transparent {pct}%);padding:0.2rem 0.4rem;border-radius:4px;">{pct:.1f}%</div>'
            bands_tbl += _table_row([name, f'{val:.5f}', bar])
        bands_tbl += '</table>'
        _card(bands_tbl)

    # ────────────────────────────────────────────
    # STEP 10: SEAT Factor
    # ────────────────────────────────────────────
    _step_header(10, "SEAT Factor", "시트 진동 전달 특성")

    st.markdown("""
**Principle:** SEAT (Seat Effective Amplitude Transmissibility)는 시트의 진동 저감/증폭 능력을 평가합니다.
""")
    st.latex(r"SEAT = \frac{a_{w,RMS}^{seat}}{a_{w,RMS}^{floor}}")
    st.markdown("- SEAT < 1: 시트가 진동을 **저감** (good)\n- SEAT > 1: 시트가 진동을 **증폭** (bad)")

    sf = R['seat_factor']
    _card(f"""<p>{_val('SEAT Factor', f'{sf["seat_factor"]:.3f}')}</p>
    <p>{_val('Seat RMS', f'{sf["rms_seat"]:.4f}', 'm/s²')} &nbsp;|&nbsp; {_val('Floor RMS', f'{sf["rms_floor"]:.4f}', 'm/s²')}</p>
    <p style="color:{'#f87171' if sf['seat_amplifies'] else '#34d399'};font-weight:600;">
    {'⚠ Seat amplifies vibration' if sf['seat_amplifies'] else '✓ Seat reduces vibration'}</p>""")

    # ────────────────────────────────────────────
    # STEP 11: Final Scoring
    # ────────────────────────────────────────────
    _step_header(11, "Final Comfort Score", "종합 승차감 점수")

    st.markdown("""
**Principle:** 여러 지표를 가중 합산하여 1–10 스케일의 종합 점수를 산출합니다.
""")
    st.latex(r"\text{Badness} = 0.4 \cdot \hat{a}_{RMS} + 0.2 \cdot \hat{VDV} + 0.15 \cdot \hat{Peak} + 0.15 \cdot \hat{E}_{low} + 0.10 \cdot \hat{E}_{high}")
    st.latex(r"\text{Score} = 10 \times (1 - \text{Badness})")

    st.markdown("""
여기서 $\\hat{x}$ 는 각 지표의 정규화 값 (0=최상, 1=최악):
- $\\hat{a}_{RMS}$ = min(RMS / 2.5, 1.0)
- $\\hat{VDV}$ = min(VDV / 30, 1.0)
- $\\hat{Peak}$ = min(Peak / 10, 1.0)
- $\\hat{E}_{low}$ = min(Low band energy / 1.5, 1.0) — 0.5~5 Hz
- $\\hat{E}_{high}$ = min(High band energy / 1.0, 1.0) — 5~20 Hz
""")

    rms_n = min(iso.rms / 2.5, 1.0)
    vdv_n = min(iso.vdv / 30.0, 1.0)
    peak_n = min(iso.peak / 10.0, 1.0)
    band = iso.band_rms or {}
    low_e = sum(band.get(k, 0) for k in ['0.5-2 Hz', '2-5 Hz'])
    high_e = sum(band.get(k, 0) for k in ['5-10 Hz', '10-20 Hz'])
    low_n = min(low_e / 1.5, 1.0)
    high_n = min(high_e / 1.0, 1.0)
    badness = 0.4*rms_n + 0.2*vdv_n + 0.15*peak_n + 0.15*low_n + 0.10*high_n

    tbl7 = '<table style="width:100%;border-collapse:collapse;">'
    tbl7 += _table_row(['Component', 'Raw', 'Normalized (0–1)', 'Weight', 'Contribution'], True)
    tbl7 += _table_row(['RMS', f'{iso.rms:.4f}', f'{rms_n:.4f}', '40%', f'{0.4*rms_n:.4f}'])
    tbl7 += _table_row(['VDV', f'{iso.vdv:.3f}', f'{vdv_n:.4f}', '20%', f'{0.2*vdv_n:.4f}'])
    tbl7 += _table_row(['Peak', f'{iso.peak:.3f}', f'{peak_n:.4f}', '15%', f'{0.15*peak_n:.4f}'])
    tbl7 += _table_row(['Low-freq Energy', f'{low_e:.4f}', f'{low_n:.4f}', '15%', f'{0.15*low_n:.4f}'])
    tbl7 += _table_row(['High-freq Energy', f'{high_e:.4f}', f'{high_n:.4f}', '10%', f'{0.10*high_n:.4f}'])
    tbl7 += _table_row([f'<b>Total Badness</b>', '', '', '', f'<b>{badness:.4f}</b>'])
    tbl7 += '</table>'
    _card(tbl7)

    from ui.dashboard import grade_color
    gc = grade_color(score['total_score'])
    _card(f"""<div style="text-align:center;padding:1rem;">
    <div style="font-size:0.9rem;color:#94a3b8;">Score = 10 × (1 − {badness:.4f})</div>
    <div style="font-size:4rem;font-weight:700;color:{gc};line-height:1;">{score['total_score']}</div>
    <div style="display:inline-block;padding:0.3rem 1.2rem;border-radius:20px;background:rgba(99,102,241,0.15);color:{gc};font-weight:600;font-size:1.1rem;margin-top:0.5rem;">{score['grade']}</div>
    </div>""")

    # Sub-scores radar
    fig_rad = go.Figure(go.Scatterpolar(
        r=list(score['sub_scores'].values()) + [list(score['sub_scores'].values())[0]],
        theta=list(score['sub_scores'].keys()) + [list(score['sub_scores'].keys())[0]],
        fill='toself', line=dict(color=C['primary'], width=2), fillcolor='rgba(129,140,248,0.15)'))
    fig_rad.update_layout(**_LAYOUT, height=380, polar=dict(radialaxis=dict(range=[0,10], gridcolor='rgba(99,102,241,0.15)'),
        angularaxis=dict(gridcolor='rgba(99,102,241,0.1)'), bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig_rad, use_container_width=True, key="tv11")

    st.markdown("**Grade Scale:**")
    grade_tbl = '<table style="width:100%;border-collapse:collapse;">'
    grade_tbl += _table_row(['Score', 'Grade', 'Level'], True)
    for lo, hi, g, lv in [(8.5, 10, 'A+', 'Luxury'), (7.5, 8.5, 'A', 'Premium'), (6.5, 7.5, 'B', 'Good'),
                           (5.0, 6.5, 'C', 'Acceptable'), (3.5, 5.0, 'D', 'Poor'), (1.0, 3.5, 'F', 'Unacceptable')]:
        hl = ' style="background:rgba(99,102,241,0.1);"' if lo <= score['total_score'] < hi or (hi == 10 and score['total_score'] >= 8.5) else ''
        grade_tbl += f'<tr{hl}><td style="padding:0.3rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);color:#cbd5e1;font-size:0.85rem;">{lo}–{hi}</td><td style="padding:0.3rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);color:#cbd5e1;font-size:0.85rem;">{g}</td><td style="padding:0.3rem 0.8rem;border-bottom:1px solid rgba(99,102,241,0.08);color:#cbd5e1;font-size:0.85rem;">{lv}</td></tr>'
    grade_tbl += '</table>'
    _card(grade_tbl)

    # ── Summary ──
    st.markdown("---")
    st.markdown("""<div style="background:linear-gradient(135deg,rgba(52,211,153,0.08),rgba(59,130,246,0.08));border:1px solid rgba(52,211,153,0.2);border-radius:12px;padding:1.2rem 1.5rem;">
    <h4 style="color:#34d399;margin:0 0 0.5rem 0;">Analysis Pipeline Summary</h4>
    <p style="color:#cbd5e1;font-size:0.9rem;line-height:1.6;">
    <b>1.</b> Vehicle Config → <b>2.</b> Suspension K&C (MR, Camber, Toe) → <b>3.</b> Compliance (Bushing) →
    <b>4.</b> Effective Rates (k_eff, c_eff) → <b>5.</b> Natural Freq & Damping → <b>6.</b> ISO 8608 Road →
    <b>7.</b> 7-DOF Full Car Model → <b>8.</b> Time Integration → <b>9.</b> ISO 2631 (Wk, RMS, VDV) →
    <b>10.</b> SEAT Factor → <b>11.</b> Final Score</p>
    </div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════
    # 계산 한계 및 유의사항
    # ══════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("""
    <h3 style="color:#fbbf24;margin-bottom:0.5rem">⚠️ 계산 한계 및 유의사항</h3>
    <p style="color:#94a3b8;font-size:0.88rem;margin-bottom:1rem">
    이 도구는 개념 설계 및 파라미터 트렌드 분석을 위한 엔지니어링 시뮬레이터입니다.
    각 모델의 가정과 한계를 반드시 이해한 후 결과를 해석하세요.
    </p>
    """, unsafe_allow_html=True)

    LIMITS = [
        ("🔴 HIGH", "7-DOF 강체 스프렁 매스 가정",
         "실차의 차체는 유연체(flexible body)입니다. 차체 굽힘/비틀림 모드(보통 25-60 Hz)를 무시하므로 "
         "고주파 진동 특성이 과소평가됩니다. 실제 NVH 분석에는 FEM + MBS 연성 해석이 필요합니다.",
         "오차 범위: 고주파(>20Hz) 영역 ±30-50%"),
        ("🔴 HIGH", "선형 스프링·타이어 모델",
         "스프링은 범프스탑 이전까지만 선형으로 가정합니다. 실제 서스펜션은 심한 범프 시 "
         "진행 스프링 특성(progressive rate)이 강해지며, 타이어는 Pacejka 모델 등 "
         "비선형 특성이 있습니다. 험로(Class D+) 결과는 신뢰도 낮음.",
         "오차 범위: 극한 하중 시 ±40-60%"),
        ("🟠 MED", "정적 K&C → 동적 캠버/토 무시",
         "K&C 해석은 정적 휠 트래블 기준입니다. 실제 주행 중 차체 롤·피치에 의한 "
         "동적 캠버 변화와 서스펜션 간 커플링은 모델에 미포함됩니다. "
         "코너링 시 타이어 접지력 변화는 별도 해석이 필요합니다.",
         "적용 범위: 수직 승차감 분석에 적합, 코너링 R&H에는 부적합"),
        ("🟠 MED", "컴플라이언스 매트릭스 선형 소변위 가정",
         "부시 컴플라이언스는 6×6 선형 매트릭스로 모델링합니다. 실제 고무 부시는 "
         "비선형 하중-변위 특성(hardening), 주파수 의존성(dynamic stiffness ratio), "
         "온도·내구 열화를 가집니다. 특히 고속(>100 km/h) 고주파 입력에서 부시의 "
         "동강성(dynamic stiffness)이 정강성의 1.3-2.0× 수준으로 증가합니다.",
         "오차 범위: 부시 기여 컴플라이언스 ±25-40%"),
        ("🟠 MED", "단순화된 SEAT Factor",
         "SEAT Factor는 시트 위치를 CG 앞 0.3m 고정 오프셋으로 추정합니다. "
         "실제 SEAT Factor는 ISO 10326-1에 따라 시트 자체의 전달 특성(시트 서스펜션, "
         "폼 특성)을 포함해야 하며, 시트 위치도 차량마다 다릅니다. "
         "현재 모델은 SEAT ≈ 1에 가깝게 나오는 경향이 있습니다.",
         "신뢰도: 트렌드 파악용, 절대값 신뢰 낮음"),
        ("🟡 LOW", "ISO 8608 노면 — 등방성 랜덤 가정",
         "노면은 PSD 기반 FFT 생성으로 통계적 랜덤 프로세스입니다. "
         "실제 노면의 비등방성(캠버, 크라운, 이음매), 장파장 언듈레이션, "
         "국부적 포트홀은 포함되지 않습니다. 매 실행마다 노면이 달라져 "
         "RMS 결과가 ±5-10% 범위에서 변동합니다.",
         "재현성: 동일 노면 재현을 위해 시드(seed) 고정 권장"),
        ("🟡 LOW", "공기역학 무시",
         "고속 주행 시 공력 리프트/다운포스에 의한 타이어 하중 변화가 무시됩니다. "
         "100 km/h 이상에서는 공력 효과가 서스펜션 거동에 영향을 미칩니다.",
         "적용 범위: 120 km/h 이하 중저속 분석에 적합"),
        ("🟡 LOW", "1D 수직 입력만 고려",
         "4개 휠의 수직 입력만 모델링합니다. 실제 도로에서는 측방·종방향 "
         "노면 불규칙성도 승차감에 기여합니다. 브레이킹/가속 시 피치 동특성 "
         "영향도 별도 분석이 필요합니다.",
         "적용 범위: 정상 주행 수직 승차감에 한정"),
        ("🟢 INFO", "모델 검증 상태",
         "이 모델은 실차 측정 데이터로 검증되지 않았습니다. "
         "결과를 실제 설계에 적용하기 전 반드시 실차 또는 Adams 등 "
         "검증된 MBS 소프트웨어와 교차 검증을 수행하세요.",
         "권장: 주요 의사결정 전 반드시 전문 소프트웨어 교차 검증"),
    ]

    severity_colors = {
        '🔴 HIGH': ('#ef4444', 'rgba(239,68,68,0.08)', 'rgba(239,68,68,0.3)'),
        '🟠 MED':  ('#f97316', 'rgba(249,115,22,0.08)', 'rgba(249,115,22,0.3)'),
        '🟡 LOW':  ('#eab308', 'rgba(234,179,8,0.08)', 'rgba(234,179,8,0.3)'),
        '🟢 INFO': ('#22c55e', 'rgba(34,197,94,0.08)', 'rgba(34,197,94,0.3)'),
    }

    for sev, title, body, note in LIMITS:
        tc, bg, border = severity_colors.get(sev, ('#94a3b8', 'rgba(100,116,139,0.08)', 'rgba(100,116,139,0.3)'))
        st.markdown(f"""
        <div style="background:{bg};border:1px solid {border};border-left:4px solid {tc};
                    border-radius:8px;padding:14px 18px;margin-bottom:10px">
          <div style="display:flex;align-items:baseline;gap:10px;margin-bottom:6px">
            <span style="font-size:0.72rem;font-weight:700;color:{tc};
                         border:1px solid {tc};border-radius:4px;padding:1px 7px;
                         white-space:nowrap">{sev}</span>
            <strong style="color:#e2e8f0;font-size:0.95rem">{title}</strong>
          </div>
          <p style="color:#94a3b8;font-size:0.84rem;margin:0 0 6px 0;line-height:1.5">{body}</p>
          <p style="color:{tc};font-size:0.78rem;margin:0;font-style:italic">📌 {note}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);
                border-radius:8px;padding:14px 18px;margin-top:8px;font-size:0.85rem;color:#94a3b8">
      <strong style="color:#a5b4fc">📖 권장 사용 방법</strong><br><br>
      ① <b>파라미터 감도 분석:</b> 어떤 부품이 승차감에 영향이 큰지 트렌드 파악<br>
      ② <b>초기 설계 가이드:</b> 스프링 레이트, 고유진동수 목표값 설정<br>
      ③ <b>비교 평가:</b> 동일 조건에서 사양 A vs B 상대 비교 (절대값보다 델타 신뢰)<br>
      ④ <b>발표 자료:</b> 개념 설명 및 설계 근거 문서화<br><br>
      <em>실차 인증 및 최종 설계에는 반드시 Adams/Car, SIMPACK 등 검증된 MBS 소프트웨어와<br>
      실차 Road Load Data(RLD) 측정 결과를 병행 사용하세요.</em>
    </div>
    """, unsafe_allow_html=True)
