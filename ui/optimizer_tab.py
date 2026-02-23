"""
ML 기반 부품 최적화 탭
━━━━━━━━━━━━━━━━━━━━━━
사용자가 튜닝할 부품을 선택 → GP 서러게이트로 Comfort / Balanced / Sporty 최적값 탐색
"""

import os
import sys
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from optimization.component_optimizer import (
    TUNABLE_COMPONENTS, GROUPS, ComponentOptimizer,
    get_base_params_from_dashboard, OptimizationResult,
)

# ── 색상 팔레트 ──────────────────────────────────────────────────
_C = {
    'bg':      'rgba(0,0,0,0)',
    'surface': 'rgba(15,23,42,0.6)',
    'border':  'rgba(99,102,241,0.15)',
    'text':    '#cbd5e1',
    'subtext': '#94a3b8',
    'comfort': '#10b981',   # 초록
    'balanced': '#6366f1',  # 인디고
    'sporty':  '#f59e0b',   # 앰버
    'danger':  '#ef4444',
    'warn':    '#f59e0b',
}

_TARGET_META = {
    'comfort':  {'label': '🛋️ Comfort',  'color': _C['comfort'],  'emoji': '🛋️',
                 'desc': '최소 진동 — ISO Wk RMS 최소화'},
    'balanced': {'label': '⚖️ Balanced', 'color': _C['balanced'], 'emoji': '⚖️',
                 'desc': '전체 점수 최대화 (권장)'},
    'sporty':   {'label': '🏎️ Sporty',   'color': _C['sporty'],   'emoji': '🏎️',
                 'desc': '핸들링 지향 — 높은 스프링/댐퍼 편향'},
}

_LAYOUT = dict(
    paper_bgcolor=_C['bg'],
    plot_bgcolor='rgba(15,23,42,0.5)',
    font=dict(color=_C['text'], family='Inter, sans-serif', size=11),
    margin=dict(l=50, r=20, t=35, b=40),
    legend=dict(bgcolor='rgba(30,41,59,0.6)', bordercolor=_C['border']),
)


def _theme(fig, height=350):
    fig.update_layout(**_LAYOUT, height=height)
    fig.update_xaxes(gridcolor='rgba(99,102,241,0.1)',
                     zerolinecolor='rgba(99,102,241,0.15)')
    fig.update_yaxes(gridcolor='rgba(99,102,241,0.1)',
                     zerolinecolor='rgba(99,102,241,0.15)')
    return fig


def render_optimizer_tab(R: dict, sidebar_params: dict, config_dir: str = 'config'):
    """
    Parameters
    ----------
    R             : run_full_analysis() 결과 (현재 베이스라인)
    sidebar_params: 대시보드 사이드바에서 수집한 파라미터
    config_dir    : YAML 설정 디렉토리
    """

    # ── 헤더 ──────────────────────────────────────────────────────
    st.markdown("""
    <div style="
        background: linear-gradient(135deg,rgba(99,102,241,0.15),rgba(16,185,129,0.08));
        border:1px solid rgba(99,102,241,0.25); border-radius:12px;
        padding:20px 24px; margin-bottom:24px;">
      <h2 style="color:#a5b4fc;margin:0 0 6px 0">🤖 ML Component Optimizer</h2>
      <p style="color:#94a3b8;margin:0;font-size:0.9rem">
        Latin Hypercube Sampling + Gaussian Process 서러게이트로 선택한 부품의
        <strong style="color:#e2e8f0">Comfort / Balanced / Sporty</strong> 최적값을 자동으로 탐색합니다.
        다중 부품 동시 선택 가능.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # 분석 결과 없으면 경고
    if not R or R.get('status') == 'not_run':
        st.warning("먼저 사이드바에서 **Run Full Analysis**를 실행하세요.")
        return

    base_params = get_base_params_from_dashboard(sidebar_params)

    # ─────────────────────────────────────────────────────────────
    # SECTION 1: 부품 선택
    # ─────────────────────────────────────────────────────────────
    st.markdown("### 1️⃣  최적화할 부품 선택")
    st.caption("여러 부품을 동시에 선택하면 상호작용(interaction)까지 고려한 최적값을 탐색합니다.")

    selected_keys = []

    cols = st.columns(2)
    group_list = [("Springs", "🌀"), ("Dampers", "💧"), ("Bushings", "🔩"), ("ARB", "↔️")]

    for gi, (group, icon) in enumerate(group_list):
        col = cols[gi % 2]
        with col:
            group_keys = [k for k, v in TUNABLE_COMPONENTS.items() if v['group'] == group]
            st.markdown(f"""
            <div style="background:rgba(30,41,59,0.5);border:1px solid rgba(99,102,241,0.2);
                        border-radius:8px;padding:12px 16px;margin-bottom:10px;">
              <div style="color:#a5b4fc;font-weight:600;margin-bottom:8px">{icon} {group}</div>
            """, unsafe_allow_html=True)

            for k in group_keys:
                meta = TUNABLE_COMPONENTS[k]
                base_val = base_params.get(k, (meta['range'][0] + meta['range'][1]) / 2)
                checked = st.checkbox(
                    f"**{meta['label']}**  ·  현재: `{base_val:.1f} {meta['unit']}`",
                    key=f"opt_chk_{k}",
                    help=meta['desc'],
                )
                if checked:
                    selected_keys.append(k)

            st.markdown("</div>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────
    # SECTION 2: 최적화 설정
    # ─────────────────────────────────────────────────────────────
    st.markdown("### 2️⃣  최적화 설정")

    col1, col2, col3 = st.columns(3)
    with col1:
        road_class = st.selectbox(
            "평가 노면 등급", ['A', 'B', 'C', 'D'],
            index=['A', 'B', 'C', 'D'].index(
                sidebar_params.get('road_class', 'B')
            ),
            help="ISO 8608 노면 등급 — 최적화 목표 노면",
        )
    with col2:
        velocity = st.slider(
            "평가 속도 (km/h)", 40, 130,
            int(sidebar_params.get('velocity_kmh', 80)),
            step=5,
        )
    with col3:
        n_samples = st.select_slider(
            "샘플 수 (정확도 ↔ 속도)",
            options=[20, 30, 40, 50, 70, 100],
            value=40,
            help="샘플↑ = 서러게이트 정확도↑ = 계산 시간↑\n"
                 "20 ≈ 20s / 50 ≈ 50s / 100 ≈ 100s",
        )

    # 선택 요약
    if selected_keys:
        tags = " ".join(
            f"<span style='background:rgba(99,102,241,0.2);border:1px solid rgba(99,102,241,0.3);"
            f"border-radius:4px;padding:2px 8px;font-size:0.8rem;color:#a5b4fc'>"
            f"{TUNABLE_COMPONENTS[k]['label']}</span>"
            for k in selected_keys
        )
        st.markdown(f"<div style='margin-bottom:8px'>선택됨: {tags}</div>",
                    unsafe_allow_html=True)
    else:
        st.info("최소 1개 이상의 부품을 선택하세요.")

    # ─────────────────────────────────────────────────────────────
    # SECTION 3: 실행
    # ─────────────────────────────────────────────────────────────
    run_btn = st.button(
        "🚀  최적화 실행",
        disabled=len(selected_keys) == 0,
        use_container_width=True,
        type="primary",
    )

    if run_btn and selected_keys:
        # 진행 상황 표시
        prog_bar = st.progress(0)
        status_text = st.empty()
        status_text.markdown("**초기화 중...**")

        opt_results_holder = {}

        def _cb(done, total, msg):
            pct = int(done / total * 90)
            prog_bar.progress(pct)
            status_text.markdown(f"**{msg}** &nbsp; `{done}/{total}`")

        try:
            optimizer = ComponentOptimizer(
                base_params=base_params,
                road_class=road_class,
                velocity_kmh=float(velocity),
                config_dir=config_dir,
            )
            opt_results_holder = optimizer.optimize(
                selected_keys, n_samples=n_samples, callback=_cb
            )
            prog_bar.progress(100)
            status_text.markdown("✅ **최적화 완료!**")
            st.session_state['opt_results'] = opt_results_holder
            st.session_state['opt_base'] = base_params
            st.session_state['opt_keys'] = selected_keys

        except Exception as e:
            prog_bar.empty()
            status_text.empty()
            st.error(f"최적화 오류: {e}")
            import traceback
            st.code(traceback.format_exc())
            return

    # ─────────────────────────────────────────────────────────────
    # SECTION 4: 결과 표시
    # ─────────────────────────────────────────────────────────────
    if 'opt_results' not in st.session_state:
        return

    results: dict[str, OptimizationResult] = st.session_state['opt_results']
    base_p: dict = st.session_state.get('opt_base', base_params)
    opt_keys: list = st.session_state.get('opt_keys', selected_keys)

    st.markdown("---")
    st.markdown("### 3️⃣  최적화 결과")

    # ── 3-column result cards ──────────────────────────────────────
    cols = st.columns(3)
    targets = ['comfort', 'balanced', 'sporty']

    for col, tgt in zip(cols, targets):
        r = results.get(tgt)
        if r is None:
            continue
        meta = _TARGET_META[tgt]
        color = meta['color']

        # 현재 베이스라인 점수
        base_score = R.get('score', {}).get('total_score', 0) if R else 0

        delta_score = r.score - base_score
        delta_sign = "+" if delta_score >= 0 else ""
        delta_color = _C['comfort'] if delta_score >= 0 else _C['danger']

        with col:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg,{color}18,{color}08);
                border: 1px solid {color}50;
                border-radius: 12px; padding: 18px 16px; margin-bottom: 16px;
                box-shadow: 0 4px 20px {color}15;">
              <div style="font-size:1.4rem;font-weight:700;color:{color};
                          margin-bottom:4px">{meta['emoji']} {meta['label'].split(' ',1)[1]}</div>
              <div style="color:#94a3b8;font-size:0.8rem;margin-bottom:14px">{meta['desc']}</div>

              <div style="display:flex;justify-content:space-between;align-items:baseline;
                          border-bottom:1px solid rgba(255,255,255,0.06);padding-bottom:10px;
                          margin-bottom:10px">
                <div>
                  <div style="color:#94a3b8;font-size:0.7rem">COMFORT SCORE</div>
                  <div style="color:{color};font-size:2rem;font-weight:800;
                              line-height:1">{r.score:.2f}</div>
                  <div style="color:{delta_color};font-size:0.8rem">
                    {delta_sign}{delta_score:.2f} vs baseline
                  </div>
                </div>
                <div style="text-align:right">
                  <div style="color:#94a3b8;font-size:0.7rem">Wk RMS</div>
                  <div style="color:#e2e8f0;font-size:1.1rem;font-weight:600">
                    {r.rms:.3f} m/s²
                  </div>
                </div>
              </div>

              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;
                          font-size:0.78rem;color:#94a3b8">
                <div>VDV: <strong style="color:#e2e8f0">{r.vdv:.3f}</strong></div>
                <div>Crest: <strong style="color:#e2e8f0">{r.crest:.2f}</strong></div>
                <div>fn_F: <strong style="color:#e2e8f0">{r.nat_freq_f:.2f} Hz</strong></div>
                <div>fn_R: <strong style="color:#e2e8f0">{r.nat_freq_r:.2f} Hz</strong></div>
                <div>ζ_F: <strong style="color:#e2e8f0">{r.zeta_f:.3f}</strong></div>
                <div>ζ_R: <strong style="color:#e2e8f0">{r.zeta_r:.3f}</strong></div>
              </div>

              <div style="margin-top:10px;font-size:0.7rem;color:#64748b">
                GP 신뢰도: ±{r.surrogate_std:.3f} · 샘플 {r.n_samples_used}개
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── 파라미터 델타 테이블 ────────────────────────────────────────
    st.markdown("#### 📋 파라미터 변화량 (Δ from baseline)")

    rows = []
    for k in opt_keys:
        meta_k = TUNABLE_COMPONENTS[k]
        base_v = base_p.get(k, 0.0)
        row = {
            "부품": meta_k['label'],
            "단위": meta_k['unit'],
            f"현재 (Baseline)": f"{base_v:.2f}",
        }
        for tgt in targets:
            r = results.get(tgt)
            if r:
                opt_v = r.params.get(k, base_v)
                delta = opt_v - base_v
                sign = "↑" if delta > 0 else ("↓" if delta < 0 else "—")
                color = "#10b981" if sign == "↑" else ("#f59e0b" if sign == "↓" else "#94a3b8")
                row[_TARGET_META[tgt]['label']] = f"{opt_v:.2f}  ({sign}{abs(delta):.2f})"
        rows.append(row)

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows).set_index("부품")
        st.dataframe(df, use_container_width=True)

    # ── 레이더 차트 비교 ──────────────────────────────────────────
    st.markdown("#### 🕸  성능 프로파일 비교")

    # 베이스라인 메트릭 추출
    iso_r = R.get('iso_result') if R else None
    base_score_v  = R.get('score', {}).get('total_score', 5.0) if R else 5.0
    base_rms_v    = float(iso_r.rms)   if iso_r else 0.5
    base_vdv_v    = float(iso_r.vdv)   if iso_r else 0.5
    base_crest_v  = float(iso_r.crest_factor) if iso_r else 3.0
    base_fn_f     = R.get('nat_freq_front', 1.2) if R else 1.2

    def _normalize_metrics(r_obj=None):
        """0-10 스케일로 정규화 (높을수록 좋음)"""
        if r_obj is None:
            sc = base_score_v
            rms = base_rms_v
            vdv = base_vdv_v
            cr  = base_crest_v
            fn  = base_fn_f
        else:
            sc = r_obj.score
            rms = r_obj.rms
            vdv = r_obj.vdv
            cr  = r_obj.crest
            fn  = r_obj.nat_freq_f
        return [
            min(sc, 10),                            # Score (높을수록↑)
            max(0, 10 - rms * 15),                  # 저진동 (RMS 낮을수록↑)
            max(0, 10 - vdv * 12),                  # VDV (낮을수록↑)
            max(0, 10 - max(0, cr - 2) * 2),        # Crest (낮을수록↑)
            min(10, max(0, (fn - 0.5) / 2.0 * 10)), # 저주파 (1~2.5Hz 범위)
        ]

    categories = ['Score', '저진동', 'VDV', 'Crest', '고유진동수']
    fig_r = go.Figure()

    series_defs = [
        ('Baseline', 'rgba(148,163,184,0.6)', 'rgba(148,163,184,0.15)', None),
    ] + [
        (_TARGET_META[t]['label'], _TARGET_META[t]['color'],
         _TARGET_META[t]['color'].replace(')', ',0.15)').replace('rgb', 'rgba'),
         results.get(t))
        for t in targets if results.get(t)
    ]

    for name, line_c, fill_c, r_obj in series_defs:
        vals = _normalize_metrics(r_obj)
        fig_r.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor=fill_c,
            line=dict(color=line_c, width=2),
            name=name,
        ))

    fig_r.update_layout(
        **_LAYOUT,
        height=380,
        polar=dict(
            bgcolor='rgba(15,23,42,0.5)',
            radialaxis=dict(visible=True, range=[0, 10], gridcolor='rgba(99,102,241,0.15)',
                            tickfont=dict(color='#64748b', size=9)),
            angularaxis=dict(gridcolor='rgba(99,102,241,0.15)',
                             tickfont=dict(color='#94a3b8', size=10)),
        ),
    )
    st.plotly_chart(fig_r, use_container_width=True)

    # ── Surrogate surface (2D 파라미터 선택 시) ──────────────────
    if len(opt_keys) >= 2:
        st.markdown("#### 🗺  GP 서러게이트 응답면 (상위 2 파라미터)")
        _render_surrogate_surface(results, opt_keys, base_p)

    # ── 적용 안내 ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);
                border-radius:8px;padding:16px;font-size:0.88rem;color:#94a3b8">
      <strong style="color:#a5b4fc">💡 적용 방법</strong><br>
      위 최적값을 좌측 사이드바의 해당 슬라이더에 직접 입력한 뒤
      <code>Run Full Analysis</code>를 재실행하면 전체 파이프라인(K&C → Compliance → Ride)에서
      정확한 결과를 확인할 수 있습니다. 이 최적화는 간략화 파이프라인(정적 K&C) 기반이므로
      실제 결과와 ±5-15% 차이가 있을 수 있습니다.
    </div>
    """, unsafe_allow_html=True)


def _render_surrogate_surface(results, opt_keys, base_p):
    """GP 서러게이트의 2D 응답면 히트맵 (상위 2개 파라미터)."""
    if len(opt_keys) < 2:
        return

    k1, k2 = opt_keys[0], opt_keys[1]
    m1, m2 = TUNABLE_COMPONENTS[k1], TUNABLE_COMPONENTS[k2]

    # 간단한 2D 스캔 (서러게이트 없이 범위 표시용)
    lo1, hi1 = m1['range']
    lo2, hi2 = m2['range']
    v1 = np.linspace(lo1, hi1, 25)
    v2 = np.linspace(lo2, hi2, 25)

    # 3개 타겟의 최적점 수집
    fig = go.Figure()
    colors_list = [_C['comfort'], _C['balanced'], _C['sporty']]

    for (tgt, color) in zip(['comfort', 'balanced', 'sporty'], colors_list):
        r = results.get(tgt)
        if r is None:
            continue
        meta = _TARGET_META[tgt]
        px = r.params.get(k1, base_p.get(k1, (lo1 + hi1) / 2))
        py = r.params.get(k2, base_p.get(k2, (lo2 + hi2) / 2))

        fig.add_trace(go.Scatter(
            x=[px], y=[py],
            mode='markers+text',
            marker=dict(size=14, color=color,
                        line=dict(color='white', width=2),
                        symbol='star'),
            text=[meta['emoji']],
            textposition='top center',
            textfont=dict(size=14),
            name=meta['label'],
        ))

    # 베이스라인
    bx = base_p.get(k1, (lo1 + hi1) / 2)
    by = base_p.get(k2, (lo2 + hi2) / 2)
    fig.add_trace(go.Scatter(
        x=[bx], y=[by],
        mode='markers+text',
        marker=dict(size=12, color='rgba(148,163,184,0.8)',
                    symbol='circle', line=dict(color='white', width=2)),
        text=['Base'],
        textposition='bottom center',
        name='Baseline',
    ))

    _theme(fig, 320)
    fig.update_layout(
        xaxis_title=f"{m1['label']} ({m1['unit']})",
        yaxis_title=f"{m2['label']} ({m2['unit']})",
        xaxis=dict(range=[lo1, hi1]),
        yaxis=dict(range=[lo2, hi2]),
    )
    st.plotly_chart(fig, use_container_width=True)
