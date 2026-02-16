# 🚗 Vehicle Ride Comfort Analyzer

전륜 맥퍼슨 / 후륜 멀티링크(4-Arm) 서스펜션 기반  
**하드포인트 → K&C → Compliance → 부시 → 등가파라미터 → Ride 시뮬레이션 → ISO 2631 평가**  
통합 승차감 분석 도구

---

## 📁 프로젝트 구조

```
ride_comfort_project/
├── config/                          # YAML 설정 파일
│   ├── front_macpherson.yaml        # 전륜 하드포인트 + 부시 + 스프링/댐퍼
│   ├── rear_multilink.yaml          # 후륜 하드포인트 + 부시 + 스프링/댐퍼
│   └── vehicle.yaml                 # 차량 전체 파라미터
│
├── vehicle/
│   ├── kinematics/
│   │   ├── macpherson.py            # 맥퍼슨 키네마틱 해석 (7-unknowns solver)
│   │   └── multilink.py             # 멀티링크 키네마틱 해석 (12-unknowns solver)
│   ├── compliance/
│   │   └── compliance_test.py       # Compliance 매트릭스 + 가상 K&C 시험
│   ├── components/
│   │   ├── bushing.py               # 부시 모델 (비선형, 주파수 의존)
│   │   └── spring_damper.py         # 스프링 (범프스톱) + 댐퍼 (비대칭)
│   └── dynamics/
│       └── full_car.py              # 7-DOF Full Car Ride 모델
│
├── road/
│   └── road_profile.py              # ISO 8608 노면 + 이벤트 노면 생성
│
├── evaluation/
│   └── iso2631.py                   # ISO 2631 평가 + 종합 스코어링
│
├── ui/
│   └── dashboard.py                 # NiceGUI 웹 대시보드
│
├── main.py                          # 통합 파이프라인 CLI
├── requirements.txt
└── README.md
```

---

## 🚀 설치 & 실행

### 1단계: Python 환경 준비

```bash
# Python 3.10+ 권장
python --version

# 가상환경 생성 (선택)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 2단계: 패키지 설치

```bash
cd ride_comfort_project
pip install -r requirements.txt
```

### 3단계: 기본 분석 실행 (CLI)

```bash
python main.py
```

출력 예시:
```
======================================================================
  차량 승차감 분석 파이프라인
  전륜: 맥퍼슨 스트럿 / 후륜: 멀티링크 (4-Arm)
======================================================================

[1/6] 설정 파일 로드 완료
[2/6] K&C 키네마틱 해석...
    전륜 K&C: 81/81 포인트 수렴
    후륜 K&C: 29/81 포인트 수렴
    전륜 Motion Ratio: 0.688
    후륜 Motion Ratio: 0.650
[3/6] Compliance 해석...
    전륜 횡방향 강성: 140.8 N/mm
    후륜 횡방향 강성: 135.1 N/mm
[4/6] 등가 파라미터 산출...
    전륜 부시 포함 Wheel Rate: 12.0 N/mm (부시 감소 9.3%)
    후륜 부시 포함 Wheel Rate: 12.1 N/mm (부시 감소 10.4%)
[5/6] Ride 시뮬레이션...
[6/6] ISO 2631 승차감 평가...

  ISO 2631 가중 RMS: 0.1347 m/s²
  쾌적성: 불쾌감 없음
  종합 점수: 9.4 / 10
  등급: A+ (Luxury)
```

### 4단계: 웹 대시보드 실행

```bash
python main.py --ui
```

브라우저에서 `http://localhost:8080` 접속

---

## ⚙️ 설정 수정 방법

### 하드포인트 변경

`config/front_macpherson.yaml` 또는 `config/rear_multilink.yaml`의
`hardpoints:` 섹션에서 좌표를 직접 수정:

```yaml
hardpoints:
  LCA_front_inner:  [ -80.0,  380.0,  180.0 ]   # [X, Y, Z] mm (SAE)
  LCA_outer:        [   0.0,  750.0,  170.0 ]
  ...
```

### 부시 강성 변경

같은 YAML 파일의 `bushings:` 섹션:

```yaml
bushings:
  LCA_front:
    k_axial:      250.0    # N/mm
    k_radial_y:   900.0    # N/mm
    k_radial_z:   900.0    # N/mm
    hardening_disp_mm: 5.0
    hardening_factor:  3.0
```

### 차량 파라미터 변경

`config/vehicle.yaml`:
```yaml
vehicle:
  wheelbase_mm: 2700.0
  total_mass_kg: 1600.0
  ...
```

---

## 🔧 분석 흐름 상세

```
[YAML 설정] ─────────────────────────────────────────────────────────
     │
     ▼
[K&C 키네마틱 해석]
  • MacPhersonKinematics.sweep_wheel_travel(-80 ~ +80mm)
  • MultiLinkKinematics.sweep_wheel_travel(-80 ~ +80mm)
  • 출력: Camber Gain, Toe Change, Track Change, Motion Ratio,
          Roll Center Height, Instant Center
     │
     ▼
[Compliance 해석]
  • ComplianceAnalyzer — 부시 세트 기반 6×6 Compliance 매트릭스
  • 가상 횡력/종력 시험 → 캠버/토 Compliance (deg/kN)
  • 등가 파라미터 산출:
    - Effective Wheel Rate = Spring Rate × MR²
    - 부시 직렬 보정: 1/k_eff = 1/k_spring + 1/k_bush
     │
     ▼
[Full Car Ride 시뮬레이션 (7-DOF)]
  • ISO 8608 랜덤 노면 + 4휠 입력 (wheelbase 지연)
  • scipy.integrate.solve_ivp (RK45)
  • 출력: CG/시트/플로어 가속도, 서스펜션 변위
     │
     ▼
[ISO 2631 승차감 평가]
  • Wk 주파수 가중 필터
  • RMS, VDV, MTVV, Crest Factor
  • 밴드별 에너지 (0.5~2, 2~5, 5~10, 10~20, 20~80 Hz)
  • SEAT Factor
  • 종합 점수 (1~10) + 등급 (A+ ~ F)
```

---

## 📊 핵심 출력 지표

| 지표 | 설명 | 좋은 값 |
|------|------|---------|
| 가중 RMS | ISO 2631 Wk 가중 수직 가속도 | < 0.315 m/s² |
| VDV | 진동 도즈 값 (충격 민감) | < 8.5 m/s^1.75 |
| Motion Ratio | 스프링 변위 / 휠 변위 | 0.6 ~ 0.8 |
| 부시 감소율 | 부시에 의한 유효 강성 감소 | 5 ~ 15% |
| 횡방향 강성 | 횡력 대비 휠 변위 | 80 ~ 200 N/mm |
| 캠버 Compliance | 횡력 대비 캠버 변화 | < 0.1 deg/kN |
| 토 Compliance | 횡력 대비 토 변화 | < 0.05 deg/kN |
| SEAT Factor | 시트/플로어 진동비 | 0.6 ~ 0.9 |

---

## 🔜 향후 확장 계획

- [ ] 후륜 멀티링크 수렴율 개선 (초기값 전략)
- [ ] 전륜 Roll Center 계산 보정
- [ ] Sobol 민감도 분석 모듈
- [ ] 이벤트 노면 (범프, 조인트) 복합 분석
- [ ] 능동 서스펜션 제어 (Sky-hook, H∞)
- [ ] Double Wishbone, Trailing Arm 토폴로지 추가
