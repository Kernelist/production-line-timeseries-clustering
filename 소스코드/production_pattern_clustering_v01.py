"""
생산 패턴 시계열 군집화 분석 v01
Passcard 생산 라인 30개 × 30일 데이터에 대해 DTW K-Means 군집화를 수행하고
5가지 패턴으로 분류하여 품질 지표와 함께 시각화합니다.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import seaborn as sns
from tslearn.clustering import TimeSeriesKMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import warnings
import os

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 한글 폰트 설정
# ─────────────────────────────────────────────
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────────
# 상수 정의
# ─────────────────────────────────────────────
N_LINES = 30        # 생산 라인 수
N_DAYS  = 30        # 분석 일수
N_CLUSTERS = 5      # 군집 수
N_TIME  = 56        # 시간 포인트 수 (7:30 ~ 16:40, 10분 간격)

# 시간 인덱스 (초 단위: 7:30=27000, 16:40=60000)
TIME_HMS = list(range(27000, 60001, 600))  # 56개

# 시간 레이블 (HH:MM 형식)
TIME_LABELS_ALL = [f"{t//3600:02d}:{(t%3600)//60:02d}" for t in TIME_HMS]

# x축 표시용 주요 시간 인덱스
TICK_TARGETS = ['07:30', '09:00', '11:00', '13:00', '15:00', '16:40']
TICK_IDX = [TIME_LABELS_ALL.index(t) for t in TICK_TARGETS if t in TIME_LABELS_ALL]
TICK_LABELS = [TIME_LABELS_ALL[i] for i in TICK_IDX]

# 패턴 이름 및 색상
PATTERN_NAMES = ['평탄패턴', '지그재그패턴', '오목패턴', '볼록패턴', '불규칙패턴']
PATTERN_COLORS = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63', '#9C27B0']

# 품질 지표 파라미터 (mean, std) per pattern
# (불량률%, 셋밸런스%, 생산량units, 재작업률%)
METRIC_PARAMS = {
    0: {'defect': (0.7, 0.15),  'sb': (94.5, 1.2), 'prod': (151, 4),  'rework': (0.35, 0.10)},
    1: {'defect': (3.1, 0.40),  'sb': (90.5, 1.8), 'prod': (157, 5),  'rework': (4.9,  0.70)},
    2: {'defect': (3.8, 0.50),  'sb': (76.5, 2.5), 'prod': (161, 6),  'rework': (1.1,  0.25)},
    3: {'defect': (4.6, 0.60),  'sb': (73.0, 2.8), 'prod': (116, 7),  'rework': (4.3,  0.65)},
    4: {'defect': (2.2, 0.70),  'sb': (83.0, 3.5), 'prod': (133, 9),  'rework': (2.4,  0.80)},
}

METRIC_LABELS = ['불량률(%)', '셋밸런스(%)', '생산량(units)', '재작업률(%)']
METRIC_KEYS   = ['defect', 'sb', 'prod', 'rework']

# ─────────────────────────────────────────────
# 출력 디렉토리 생성
# ─────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 패턴별 시계열 생성 함수
# ─────────────────────────────────────────────
def make_flat(n=N_TIME, seed=None):
    """평탄패턴: 달성률 ~0.87 유지"""
    rng = np.random.default_rng(seed)
    return np.clip(0.87 + rng.normal(0, 0.025, n), 0.5, 1.0)


def make_zigzag(n=N_TIME, seed=None):
    """지그재그패턴: 2 스텝마다 고저 교번 (period=4)"""
    rng = np.random.default_rng(seed)
    base = np.array([0.94 if (i // 2) % 2 == 0 else 0.62 for i in range(n)])
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)


def make_concave(n=N_TIME, seed=None):
    """오목패턴(U형): 시작·끝 높고 중간 낮음 → 0.88 - 0.38*sin(x)"""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi, n)
    base = 0.88 - 0.38 * np.sin(x)
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)


def make_convex(n=N_TIME, seed=None):
    """볼록패턴(역U형): 시작·끝 낮고 중간 높음 → 0.52 + 0.36*sin(x)"""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi, n)
    base = 0.52 + 0.36 * np.sin(x)
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)


def make_irregular(n=N_TIME, seed=None):
    """불규칙패턴: 고분산 랜덤 노이즈 ~N(0.70, 0.12)"""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0.70, 0.12, n), 0.3, 1.0)


PATTERN_GENERATORS = [make_flat, make_zigzag, make_concave, make_convex, make_irregular]


# ─────────────────────────────────────────────
# 라인별 패턴 할당 정의
# ─────────────────────────────────────────────
def get_line_pattern_sequence(line_idx):
    """
    라인 인덱스(0-29)에 따라 30일간 패턴 순서 반환
    0(평탄), 1(지그재그), 2(오목), 3(볼록), 4(불규칙)
    """
    rng = np.random.default_rng(line_idx * 7 + 13)

    if line_idx < 6:        # 라인 1-6: 평탄 지배 (20-27일)
        n_flat = rng.integers(20, 28)
        n_other = N_DAYS - n_flat
        others = rng.choice([1, 4], size=n_other)
        seq = [0] * n_flat + list(others)
    elif line_idx < 12:     # 라인 7-12: 지그재그 지배
        n_zz = rng.integers(18, 26)
        n_other = N_DAYS - n_zz
        others = rng.choice([0, 2, 4], size=n_other)
        seq = [1] * n_zz + list(others)
    elif line_idx < 18:     # 라인 13-18: 오목 지배
        n_cc = rng.integers(18, 25)
        n_other = N_DAYS - n_cc
        others = rng.choice([3, 4, 0], size=n_other)
        seq = [2] * n_cc + list(others)
    elif line_idx < 24:     # 라인 19-24: 볼록 지배
        n_cv = rng.integers(18, 25)
        n_other = N_DAYS - n_cv
        others = rng.choice([2, 4, 1], size=n_other)
        seq = [3] * n_cv + list(others)
    else:                   # 라인 25-30: 불규칙/혼합
        choices = [0, 1, 2, 3, 4]
        weights = rng.dirichlet(np.ones(5))
        seq = list(rng.choice(choices, size=N_DAYS, p=weights))

    rng.shuffle(seq)
    return seq[:N_DAYS]


# ─────────────────────────────────────────────
# 합성 데이터 생성
# ─────────────────────────────────────────────
def generate_data():
    """30 라인 × 30일 시계열 데이터 및 진짜 레이블 생성"""
    print("  [1/5] 합성 데이터 생성 중...")
    all_series = []
    true_labels = []
    line_day_patterns = []  # shape (30, 30)

    for line_i in range(N_LINES):
        day_patterns = get_line_pattern_sequence(line_i)
        line_day_patterns.append(day_patterns)
        for day_j, pat in enumerate(day_patterns):
            seed = line_i * 100 + day_j
            ts = PATTERN_GENERATORS[pat](seed=seed)
            all_series.append(ts)
            true_labels.append(pat)

    X = np.array(all_series)                    # (900, 56)
    true_labels = np.array(true_labels)
    line_day_matrix = np.array(line_day_patterns)  # (30, 30)
    return X, true_labels, line_day_matrix


# ─────────────────────────────────────────────
# DTW K-Means 군집화
# ─────────────────────────────────────────────
def run_clustering(X):
    """MinMaxScaler 정규화 후 DTW K-Means 수행"""
    print("  [2/5] DTW K-Means 군집화 수행 중 (약 1-2분 소요)...")
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(X)            # (900, 56)
    X_3d = X_norm.reshape(X_norm.shape[0], X_norm.shape[1], 1)  # tslearn 형식

    model = TimeSeriesKMeans(
        n_clusters=N_CLUSTERS,
        metric='dtw',
        max_iter=20,
        random_state=42,
        n_jobs=1,
    )
    cluster_labels = model.fit_predict(X_3d)
    centroids = model.cluster_centers_  # (5, 56, 1)
    return cluster_labels, centroids, X_norm


def map_clusters_to_patterns(cluster_labels, true_labels):
    """다수결 투표로 군집 번호 → 패턴 번호 매핑 테이블 반환"""
    print("  [3/5] 군집-패턴 매핑 중...")
    mapping = {}
    for c in range(N_CLUSTERS):
        mask = cluster_labels == c
        if mask.sum() == 0:
            mapping[c] = c
            continue
        votes = true_labels[mask]
        mapping[c] = int(np.bincount(votes).argmax())
    # 군집 번호 → 패턴 번호 배열
    mapped = np.array([mapping[c] for c in cluster_labels])
    return mapping, mapped


# ─────────────────────────────────────────────
# 품질 지표 생성
# ─────────────────────────────────────────────
def generate_metrics(mapped_labels):
    """각 샘플의 매핑된 패턴에 따라 품질 지표 생성"""
    n = len(mapped_labels)
    rng = np.random.default_rng(99)
    metrics = {k: np.zeros(n) for k in METRIC_KEYS}
    for i, pat in enumerate(mapped_labels):
        p = METRIC_PARAMS[pat]
        metrics['defect'][i]  = max(0, rng.normal(*p['defect']))
        metrics['sb'][i]      = min(100, max(0, rng.normal(*p['sb'])))
        metrics['prod'][i]    = max(0, rng.normal(*p['prod']))
        metrics['rework'][i]  = max(0, rng.normal(*p['rework']))
    return metrics


# ─────────────────────────────────────────────
# Figure 1: 패턴 개요
# ─────────────────────────────────────────────
def plot_figure1(X, X_norm, cluster_labels, mapped_labels, centroids, mapping, metrics):
    """
    Fig1: 3행 레이아웃
      행1: 각 패턴 시계열 (회색 + 센트로이드)
      행2: 품질 지표별 막대그래프
      행3: 레이더 차트
    """
    print("  [4a/5] Figure 1 생성 중...")
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('생산 패턴 DTW 군집화 결과', fontsize=16, fontweight='bold', y=0.98)

    gs_outer = gridspec.GridSpec(3, 1, figure=fig, hspace=0.45,
                                 top=0.94, bottom=0.05)

    # ── 행 1: 패턴별 시계열 ──
    gs_row1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_outer[0], wspace=0.35)

    # 군집 번호 → 패턴 번호 역 매핑 (패턴 순서대로 subplot 배치)
    pat_to_cluster = {v: k for k, v in mapping.items()}

    for pat_idx in range(N_CLUSTERS):
        ax = fig.add_subplot(gs_row1[pat_idx])
        c_num = pat_to_cluster.get(pat_idx, pat_idx)
        mask = cluster_labels == c_num
        series_in_cluster = X_norm[mask]        # 정규화된 시계열

        # 개별 시계열 (회색)
        for ts in series_in_cluster:
            ax.plot(ts, color='grey', alpha=0.3, linewidth=0.8)

        # 센트로이드
        centroid = centroids[c_num, :, 0]
        ax.plot(centroid, color=PATTERN_COLORS[pat_idx],
                linewidth=2.5, label='센트로이드')

        ax.set_title(f'{PATTERN_NAMES[pat_idx]}\n(n={mask.sum()})',
                     fontsize=9, fontweight='bold',
                     color=PATTERN_COLORS[pat_idx])
        ax.set_xticks(TICK_IDX)
        ax.set_xticklabels(TICK_LABELS, rotation=45, fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel('달성률' if pat_idx == 0 else '', fontsize=8)
        ax.set_xlabel('시간', fontsize=7)
        ax.grid(True, alpha=0.3, linewidth=0.5)

    # ── 행 2: 품질 지표 막대그래프 ──
    gs_row2 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.4)

    metric_means = {}
    metric_stds  = {}
    for key in METRIC_KEYS:
        means, stds = [], []
        for pat in range(N_CLUSTERS):
            m = METRIC_PARAMS[pat][key]
            means.append(m[0])
            stds.append(m[1])
        metric_means[key] = means
        metric_stds[key]  = stds

    better_dir = {'defect': '↓', 'sb': '↑', 'prod': '↑', 'rework': '↓'}

    for m_idx, key in enumerate(METRIC_KEYS):
        ax = fig.add_subplot(gs_row2[m_idx])
        x = np.arange(N_CLUSTERS)
        bars = ax.bar(x, metric_means[key], yerr=metric_stds[key],
                      color=PATTERN_COLORS, alpha=0.85, capsize=4,
                      error_kw={'elinewidth': 1.2, 'ecolor': 'black'})
        mean_all = np.mean(metric_means[key])
        ax.axhline(mean_all, color='black', linestyle='--',
                   linewidth=1.0, alpha=0.6, label=f'평균={mean_all:.1f}')
        arrow = better_dir[key]
        ax.set_title(f'{METRIC_LABELS[m_idx]} {arrow}', fontsize=9, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([n[:3] for n in PATTERN_NAMES], rotation=30, fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, axis='y', alpha=0.3)

    # ── 행 3: 레이더 차트 ──
    gs_row3 = gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=gs_outer[2])
    ax_radar = fig.add_subplot(gs_row3[0], polar=True)

    # 지표 정규화 (0-1, 불량/재작업은 반전)
    raw_means = np.array([[METRIC_PARAMS[p][k][0] for k in METRIC_KEYS]
                           for p in range(N_CLUSTERS)])  # (5,4)
    norm_means = raw_means.copy().astype(float)
    for col, key in enumerate(METRIC_KEYS):
        col_min = norm_means[:, col].min()
        col_max = norm_means[:, col].max()
        rng_ = col_max - col_min if col_max != col_min else 1.0
        norm_means[:, col] = (norm_means[:, col] - col_min) / rng_
        if key in ('defect', 'rework'):  # 낮을수록 좋음 → 반전
            norm_means[:, col] = 1.0 - norm_means[:, col]

    n_metrics = len(METRIC_KEYS)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]
    radar_labels = ['불량률\n(반전)', '셋밸런스', '생산량', '재작업률\n(반전)']

    for pat in range(N_CLUSTERS):
        vals = norm_means[pat].tolist()
        vals += vals[:1]
        ax_radar.plot(angles, vals, color=PATTERN_COLORS[pat],
                      linewidth=2, label=PATTERN_NAMES[pat])
        ax_radar.fill(angles, vals, color=PATTERN_COLORS[pat], alpha=0.15)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(radar_labels, fontsize=9)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title('패턴별 품질 지표 종합 비교 (정규화, 높을수록 좋음)',
                        fontsize=11, fontweight='bold', pad=20)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)

    save_path = os.path.join(OUTPUT_DIR, 'fig1_pattern_overview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# Figure 2: 라인별 분류 결과
# ─────────────────────────────────────────────
def plot_figure2(line_day_matrix, mapped_labels):
    """
    Fig2: 2행 레이아웃
      행1: 30 라인 × 패턴 누적 가로 막대그래프
      행2: 30 라인 × 30일 히트맵
    """
    print("  [4b/5] Figure 2 생성 중...")
    fig, axes = plt.subplots(2, 1, figsize=(20, 14),
                             gridspec_kw={'height_ratios': [1, 1.2]})
    fig.suptitle('생산 라인별 패턴 분류 결과', fontsize=15, fontweight='bold', y=0.99)

    line_names = [f'LINE-{i+1:02d}' for i in range(N_LINES)]

    # ── 행 1: 누적 가로 막대 ──
    ax1 = axes[0]
    day_counts = np.zeros((N_LINES, N_CLUSTERS), dtype=int)
    for li in range(N_LINES):
        for d in range(N_DAYS):
            pat = line_day_matrix[li, d]
            day_counts[li, pat] += 1

    lefts = np.zeros(N_LINES)
    for pat in range(N_CLUSTERS):
        vals = day_counts[:, pat]
        bars = ax1.barh(line_names, vals, left=lefts,
                        color=PATTERN_COLORS[pat], label=PATTERN_NAMES[pat], alpha=0.85)
        # 비율 레이블 (15% 이상이면 표시)
        for i, (v, l) in enumerate(zip(vals, lefts)):
            pct = v / N_DAYS * 100
            if pct >= 15:
                ax1.text(l + v / 2, i, f'{pct:.0f}%',
                         ha='center', va='center', fontsize=6.5, color='white',
                         fontweight='bold')
        lefts += vals

    ax1.set_xlim(0, N_DAYS)
    ax1.set_xlabel('일수', fontsize=9)
    ax1.set_title('라인별 패턴 일수 분포', fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=8, ncol=5)
    ax1.invert_yaxis()
    ax1.grid(True, axis='x', alpha=0.3)

    # ── 행 2: 히트맵 ──
    ax2 = axes[1]
    import matplotlib.colors as mcolors

    cmap = mcolors.ListedColormap(PATTERN_COLORS)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    im = ax2.imshow(line_day_matrix, aspect='auto', cmap=cmap, norm=norm,
                    interpolation='nearest')

    # x축: 날짜 (5일 간격으로 표시)
    date_labels = [f'D{d+1:02d}' for d in range(N_DAYS)]
    tick_every = 5
    ax2.set_xticks(range(0, N_DAYS, tick_every))
    ax2.set_xticklabels([date_labels[i] for i in range(0, N_DAYS, tick_every)],
                        rotation=45, fontsize=8)
    ax2.set_yticks(range(N_LINES))
    ax2.set_yticklabels(line_names, fontsize=7)
    ax2.set_xlabel('날짜', fontsize=9)
    ax2.set_ylabel('생산 라인', fontsize=9)
    ax2.set_title('라인-일별 패턴 히트맵', fontsize=11, fontweight='bold')

    # 컬러바 (패턴 이름 레이블)
    cbar = fig.colorbar(im, ax=ax2, orientation='vertical', pad=0.02,
                        ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(PATTERN_NAMES, fontsize=8)
    cbar.set_label('패턴', fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'fig2_line_classification.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# Figure 3: 지표 요약
# ─────────────────────────────────────────────
def plot_figure3():
    """
    Fig3: 상단 개별 레이더 5개 + 하단 요약 테이블
    """
    print("  [4c/5] Figure 3 생성 중...")
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle('패턴별 품질 지표 상세 분석', fontsize=15, fontweight='bold', y=0.99)

    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.5,
                           top=0.94, bottom=0.04, height_ratios=[1.5, 1])

    # ── 상단: 개별 레이더 5개 ──
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.6)

    n_metrics = len(METRIC_KEYS)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]
    radar_labels = ['불량률\n(반전)', '셋밸런스', '생산량', '재작업률\n(반전)']

    # 정규화 (동일 기준)
    raw_means = np.array([[METRIC_PARAMS[p][k][0] for k in METRIC_KEYS]
                           for p in range(N_CLUSTERS)])
    norm_means = raw_means.copy().astype(float)
    for col, key in enumerate(METRIC_KEYS):
        col_min = norm_means[:, col].min()
        col_max = norm_means[:, col].max()
        rng_ = col_max - col_min if col_max != col_min else 1.0
        norm_means[:, col] = (norm_means[:, col] - col_min) / rng_
        if key in ('defect', 'rework'):
            norm_means[:, col] = 1.0 - norm_means[:, col]

    for pat in range(N_CLUSTERS):
        ax = fig.add_subplot(gs_top[pat], polar=True)
        vals = norm_means[pat].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, color=PATTERN_COLORS[pat], linewidth=2)
        ax.fill(angles, vals, color=PATTERN_COLORS[pat], alpha=0.35)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(radar_labels, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=5)
        ax.set_title(PATTERN_NAMES[pat], fontsize=9, fontweight='bold',
                     color=PATTERN_COLORS[pat], pad=10)

    # ── 하단: 요약 테이블 ──
    ax_tbl = fig.add_subplot(gs[1])
    ax_tbl.axis('off')

    col_headers = ['패턴'] + METRIC_LABELS
    table_data = []
    for pat in range(N_CLUSTERS):
        row = [PATTERN_NAMES[pat]]
        for key in METRIC_KEYS:
            m, s = METRIC_PARAMS[pat][key]
            row.append(f'{m:.1f} ± {s:.2f}')
        table_data.append(row)

    table = ax_tbl.table(
        cellText=table_data,
        colLabels=col_headers,
        cellLoc='center',
        loc='center',
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # 헤더 스타일
    for col in range(len(col_headers)):
        cell = table[(0, col)]
        cell.set_facecolor('#37474F')
        cell.set_text_props(color='white', fontweight='bold')

    # 셀 색상: 각 열에서 최적값=녹색, 최악값=빨강
    better_higher = {'sb': True, 'prod': True, 'defect': False, 'rework': False}
    for m_idx, key in enumerate(METRIC_KEYS):
        col_vals = [METRIC_PARAMS[p][key][0] for p in range(N_CLUSTERS)]
        best_pat  = int(np.argmax(col_vals) if better_higher[key] else np.argmin(col_vals))
        worst_pat = int(np.argmin(col_vals) if better_higher[key] else np.argmax(col_vals))
        for pat in range(N_CLUSTERS):
            cell = table[(pat + 1, m_idx + 1)]
            cell.set_facecolor(PATTERN_COLORS[pat])
            cell.set_text_props(color='white')
            if pat == best_pat:
                cell.set_facecolor('#1B5E20')  # 진한 녹색
            elif pat == worst_pat:
                cell.set_facecolor('#B71C1C')  # 진한 빨강

    # 패턴 이름 셀 색상
    for pat in range(N_CLUSTERS):
        cell = table[(pat + 1, 0)]
        cell.set_facecolor(PATTERN_COLORS[pat])
        cell.set_text_props(color='white', fontweight='bold')

    ax_tbl.set_title('패턴별 품질 지표 요약 (녹색=최고, 빨강=최저)',
                     fontsize=10, fontweight='bold', pad=8)

    save_path = os.path.join(OUTPUT_DIR, 'fig3_metrics_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# 최종 요약 출력
# ─────────────────────────────────────────────
def print_summary(cluster_labels, mapped_labels, true_labels, mapping):
    """최종 요약 DataFrame 출력"""
    print("\n" + "=" * 60)
    print("  [5/5] 최종 요약")
    print("=" * 60)

    # 군집-패턴 매핑 정보
    print("\n[군집-패턴 매핑]")
    for c, p in mapping.items():
        count = (cluster_labels == c).sum()
        print(f"  군집 {c} → {PATTERN_NAMES[p]} (n={count})")

    # 패턴별 통계
    rows = []
    for pat in range(N_CLUSTERS):
        mask = mapped_labels == pat
        n = mask.sum()
        row = {
            '패턴': PATTERN_NAMES[pat],
            '샘플수': n,
            '비율(%)': f'{n / len(mapped_labels) * 100:.1f}',
        }
        for key, label in zip(METRIC_KEYS, METRIC_LABELS):
            m, s = METRIC_PARAMS[pat][key]
            row[label] = f'{m:.2f}±{s:.2f}'
        rows.append(row)

    df_summary = pd.DataFrame(rows)
    print("\n[패턴별 품질 지표 요약]")
    print(df_summary.to_string(index=False))

    # 정확도 (진짜 레이블 vs 매핑된 레이블)
    accuracy = (mapped_labels == true_labels).mean() * 100
    print(f"\n[군집화 정확도 (매핑 후)]: {accuracy:.1f}%")
    print("=" * 60)
    return df_summary


# ─────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  생산 패턴 시계열 군집화 분석 v01")
    print("  Passcard 생산 라인 30개 × 30일 DTW K-Means")
    print("=" * 60)

    # 데이터 생성
    X, true_labels, line_day_matrix = generate_data()
    print(f"  생성된 시계열 수: {X.shape[0]}개 ({N_LINES}라인 × {N_DAYS}일)")
    print(f"  시계열 길이: {X.shape[1]} 포인트 (07:30 ~ 16:40, 10분 간격)")

    # DTW 군집화
    cluster_labels, centroids, X_norm = run_clustering(X)

    # 군집-패턴 매핑
    mapping, mapped_labels = map_clusters_to_patterns(cluster_labels, true_labels)

    # 품질 지표 생성
    metrics = generate_metrics(mapped_labels)

    # 시각화 생성
    print("\n  시각화 생성 중...")
    plot_figure1(X, X_norm, cluster_labels, mapped_labels, centroids, mapping, metrics)
    plot_figure2(line_day_matrix, mapped_labels)
    plot_figure3()

    # 최종 요약 출력
    df_summary = print_summary(cluster_labels, mapped_labels, true_labels, mapping)

    print(f"\n  출력 파일 저장 위치: {OUTPUT_DIR}")
    print("  완료.\n")
