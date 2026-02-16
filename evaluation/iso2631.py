"""
ISO 2631-1 승차감 평가 모듈
- 주파수 가중 필터 (Wk, Wd, Wf)
- RMS, VDV, MTVV, Crest Factor
- SEAT Factor
"""

import numpy as np
from scipy import signal
from dataclasses import dataclass


# ISO 2631 쾌적성 기준
COMFORT_LEVELS = [
    (0.315, "불쾌감 없음"),
    (0.63,  "약간 불편"),
    (1.0,   "상당히 불편"),
    (1.6,   "불편"),
    (2.5,   "매우 불편"),
    (float('inf'), "극도로 불편"),
]


@dataclass
class ISO2631Result:
    """ISO 2631 평가 결과"""
    # 가중 가속도
    weighted_accel: np.ndarray       # 시간 영역 가중 가속도 [m/s²]

    # 핵심 지표
    rms: float                       # 가중 RMS [m/s²]
    vdv: float                       # Vibration Dose Value [m/s^1.75]
    mtvv: float                      # Maximum Transient Vibration Value [m/s²]
    crest_factor: float              # Crest Factor
    peak: float                      # 최대 가중 가속도 [m/s²]

    # 쾌적성 등급
    comfort_level: str

    # 주파수 분석
    freq_hz: np.ndarray = None
    psd_weighted: np.ndarray = None  # 가중 PSD [(m/s²)²/Hz]
    psd_unweighted: np.ndarray = None

    # 밴드별 에너지
    band_rms: dict = None


class ISO2631Evaluator:
    """ISO 2631-1 기반 승차감 평가기"""

    def __init__(self, fs: float = 1000.0):
        """
        fs: 샘플링 주파수 [Hz]
        """
        self.fs = fs

    def evaluate(self, acceleration: np.ndarray,
                 weighting: str = 'Wk',
                 axis: str = 'z') -> ISO2631Result:
        """
        ISO 2631 평가 실행

        acceleration: 시간 영역 가속도 [m/s²]
        weighting: 'Wk' (수직), 'Wd' (수평), 'Wf' (멀미)
        axis: 'x', 'y', 'z'
        """
        # 주파수 가중 적용
        weighted = self._apply_frequency_weighting(acceleration, weighting)

        # RMS
        rms = np.sqrt(np.mean(weighted ** 2))

        # VDV (4제곱 평균)
        dt = 1.0 / self.fs
        T = len(weighted) * dt
        vdv = (np.sum(np.abs(weighted) ** 4) * dt) ** 0.25

        # MTVV (1초 윈도우 이동 RMS의 최대값)
        window_samples = int(self.fs)
        if len(weighted) > window_samples:
            running_rms = np.array([
                np.sqrt(np.mean(weighted[i:i+window_samples] ** 2))
                for i in range(len(weighted) - window_samples)
            ])
            mtvv = np.max(running_rms)
        else:
            mtvv = rms

        # Crest Factor
        peak = np.max(np.abs(weighted))
        crest_factor = peak / rms if rms > 0 else 0

        # 쾌적성 등급
        comfort = "극도로 불편"
        for threshold, level in COMFORT_LEVELS:
            if rms < threshold:
                comfort = level
                break

        # PSD 분석
        nperseg = min(len(weighted), int(self.fs * 2))
        freq, psd_w = signal.welch(weighted, fs=self.fs, nperseg=nperseg)
        _, psd_uw = signal.welch(acceleration, fs=self.fs, nperseg=nperseg)

        # 밴드별 RMS
        bands = {
            '0.5-2 Hz': (0.5, 2),
            '2-5 Hz': (2, 5),
            '5-10 Hz': (5, 10),
            '10-20 Hz': (10, 20),
            '20-50 Hz': (20, 50),
            '50-80 Hz': (50, 80),
        }
        band_rms = {}
        for name, (f_low, f_high) in bands.items():
            mask = (freq >= f_low) & (freq <= f_high)
            if np.any(mask):
                df = freq[1] - freq[0] if len(freq) > 1 else 1
                band_energy = np.sum(psd_w[mask]) * df
                band_rms[name] = np.sqrt(band_energy)
            else:
                band_rms[name] = 0.0

        return ISO2631Result(
            weighted_accel=weighted,
            rms=rms,
            vdv=vdv,
            mtvv=mtvv,
            crest_factor=crest_factor,
            peak=peak,
            comfort_level=comfort,
            freq_hz=freq,
            psd_weighted=psd_w,
            psd_unweighted=psd_uw,
            band_rms=band_rms,
        )

    def compute_seat_factor(self, accel_seat: np.ndarray,
                            accel_floor: np.ndarray,
                            weighting: str = 'Wk') -> dict:
        """
        SEAT Factor 계산

        SEAT = RMS(seat) / RMS(floor)
        SEAT < 1: 시트가 진동 저감
        SEAT > 1: 시트가 진동 증폭
        """
        w_seat = self._apply_frequency_weighting(accel_seat, weighting)
        w_floor = self._apply_frequency_weighting(accel_floor, weighting)

        rms_seat = np.sqrt(np.mean(w_seat ** 2))
        rms_floor = np.sqrt(np.mean(w_floor ** 2))

        seat_factor = rms_seat / rms_floor if rms_floor > 0 else 1.0

        return {
            'seat_factor': seat_factor,
            'rms_seat': rms_seat,
            'rms_floor': rms_floor,
            'seat_amplifies': seat_factor > 1.0,
        }

    def _apply_frequency_weighting(self, accel: np.ndarray,
                                    weighting: str = 'Wk') -> np.ndarray:
        """
        ISO 2631 주파수 가중 필터 적용

        간이 구현: Butterworth 밴드패스로 근사
        (정밀 구현 시 IIR 필터 체인 사용)
        """
        if weighting == 'Wk':
            # 수직 축 — 4~12.5 Hz 피크 (인체 공진)
            return self._wk_filter(accel)
        elif weighting == 'Wd':
            # 수평 축 — 1~2 Hz 피크
            return self._wd_filter(accel)
        elif weighting == 'Wf':
            # 멀미 — 0.1~0.5 Hz
            return self._wf_filter(accel)
        else:
            return accel

    def _wk_filter(self, accel: np.ndarray) -> np.ndarray:
        """
        Wk 가중 필터 (수직 방향)

        ISO 2631-1 Wk 특성 근사:
        - 0.5~2 Hz: 점진적 증가
        - 2~12.5 Hz: 최대 감도 (게인 ≈ 1.0)
        - 12.5~80 Hz: 점진적 감소

        밴드패스 + 셸빙으로 근사
        """
        nyq = self.fs / 2.0

        # 메인 밴드패스: 0.4 ~ 100 Hz
        if nyq > 100:
            b_bp, a_bp = signal.butter(2, [0.4 / nyq, 100 / nyq], btype='band')
        else:
            b_bp, a_bp = signal.butter(2, [0.4 / nyq, 0.95], btype='band')

        filtered = signal.filtfilt(b_bp, a_bp, accel)

        # 고주파 감쇠 (12.5 Hz 이상): 추가 로우패스
        if nyq > 12.5:
            b_lp, a_lp = signal.butter(2, 12.5 / nyq)
            high_cut = signal.filtfilt(b_lp, a_lp, accel)
            # Wk 특성: 고주파 부분은 6dB/oct 감쇠
            # 간이: 원본과 로우패스의 가중 합
            filtered = 0.6 * filtered + 0.4 * high_cut

        return filtered

    def _wd_filter(self, accel: np.ndarray) -> np.ndarray:
        """Wd 가중 필터 (수평 방향)"""
        nyq = self.fs / 2.0
        if nyq > 80:
            b, a = signal.butter(2, [0.4 / nyq, 80 / nyq], btype='band')
        else:
            b, a = signal.butter(2, [0.4 / nyq, 0.95], btype='band')
        return signal.filtfilt(b, a, accel)

    def _wf_filter(self, accel: np.ndarray) -> np.ndarray:
        """Wf 가중 필터 (멀미)"""
        nyq = self.fs / 2.0
        if nyq > 0.5:
            b, a = signal.butter(2, [0.1 / nyq, min(0.5 / nyq, 0.95)], btype='band')
            return signal.filtfilt(b, a, accel)
        return accel


class RideComfortScorer:
    """
    종합 승차감 점수 산출

    ISO 2631 결과 + 밴드별 에너지를 종합하여
    1~10 스케일 점수 산출
    """

    # 가중치 (튜닝 가능)
    WEIGHT_RMS = 0.4
    WEIGHT_VDV = 0.2
    WEIGHT_PEAK = 0.15
    WEIGHT_LOW_FREQ = 0.15   # 0.5~5 Hz (1차 승차감)
    WEIGHT_HIGH_FREQ = 0.10  # 5~20 Hz (2차 승차감)

    def score(self, iso_result: ISO2631Result) -> dict:
        """
        종합 점수 산출

        Returns:
            dict with 'total_score' (1~10), 'sub_scores', 'grade'
        """
        # 각 지표를 0~1 정규화 (나쁠수록 1에 가까움)
        rms_norm = min(iso_result.rms / 2.5, 1.0)
        vdv_norm = min(iso_result.vdv / 30.0, 1.0)
        peak_norm = min(iso_result.peak / 10.0, 1.0)

        # 밴드별
        band = iso_result.band_rms or {}
        low_energy = sum(
            band.get(k, 0) for k in ['0.5-2 Hz', '2-5 Hz']
        )
        high_energy = sum(
            band.get(k, 0) for k in ['5-10 Hz', '10-20 Hz']
        )
        low_norm = min(low_energy / 1.5, 1.0)
        high_norm = min(high_energy / 1.0, 1.0)

        # 가중 합산 (나쁠수록 높음)
        badness = (
            self.WEIGHT_RMS * rms_norm +
            self.WEIGHT_VDV * vdv_norm +
            self.WEIGHT_PEAK * peak_norm +
            self.WEIGHT_LOW_FREQ * low_norm +
            self.WEIGHT_HIGH_FREQ * high_norm
        )

        # 점수 변환: 10 (최고) ~ 1 (최악)
        total_score = max(1.0, min(10.0, 10.0 * (1.0 - badness)))

        # 등급
        if total_score >= 8.5:
            grade = 'A+ (Luxury)'
        elif total_score >= 7.5:
            grade = 'A (Premium)'
        elif total_score >= 6.5:
            grade = 'B (Good)'
        elif total_score >= 5.0:
            grade = 'C (Acceptable)'
        elif total_score >= 3.5:
            grade = 'D (Poor)'
        else:
            grade = 'F (Unacceptable)'

        return {
            'total_score': round(total_score, 1),
            'grade': grade,
            'sub_scores': {
                'rms': round(10 * (1 - rms_norm), 1),
                'vdv': round(10 * (1 - vdv_norm), 1),
                'peak': round(10 * (1 - peak_norm), 1),
                'primary_ride': round(10 * (1 - low_norm), 1),
                'secondary_ride': round(10 * (1 - high_norm), 1),
            },
            'iso2631_comfort': iso_result.comfort_level,
        }
