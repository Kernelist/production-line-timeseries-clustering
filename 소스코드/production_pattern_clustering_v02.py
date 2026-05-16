"""
생산 패턴 시계열 군집화 분석 v02
v01 기능 + Hotelling T^2 관리도 기반 패턴 이탈 감지 시스템

주요 추가 기능:
  - 클러스터별 PCA 기반 Hotelling T^2 통계량 계산
  - F-분포 기반 UCL (Upper Control Limit) 산출
  - Figure 4: 클러스터별 T^2 관리도 (이탈 감지 시각화)
  - Figure 5: 라인-일별 T^2 히트맵 + 이탈 오버레이
  - 이탈 감지 보고서 출력
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import seaborn as sns
from tslearn.clustering import TimeSeriesKMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from scipy.stats import f as f_dist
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
N_LINES = 30
N_DAYS  = 30
N_CLUSTERS = 5
N_TIME  = 56

TIME_HMS = list(range(27000, 60001, 600))
TIME_LABELS_ALL = [f"{t//3600:02d}:{(t%3600)//60:02d}" for t in TIME_HMS]

TICK_TARGETS = ['07:30', '09:00', '11:00', '13:00', '15:00', '16:40']
TICK_IDX = [TIME_LABELS_ALL.index(t) for t in TICK_TARGETS if t in TIME_LABELS_ALL]
TICK_LABELS = [TIME_LABELS_ALL[i] for i in TICK_IDX]

PATTERN_NAMES = ['평탄패턴', '지그재그패턴', '오목패턴', '볼록패턴', '불규칙패턴']
PATTERN_COLORS = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63', '#9C27B0']

METRIC_PARAMS = {
    0: {'defect': (0.7, 0.15),  'sb': (94.5, 1.2), 'prod': (151, 4),  'rework': (0.35, 0.10)},
    1: {'defect': (3.1, 0.40),  'sb': (90.5, 1.8), 'prod': (157, 5),  'rework': (4.9,  0.70)},
    2: {'defect': (3.8, 0.50),  'sb': (76.5, 2.5), 'prod': (161, 6),  'rework': (1.1,  0.25)},
    3: {'defect': (4.6, 0.60),  'sb': (73.0, 2.8), 'prod': (116, 7),  'rework': (4.3,  0.65)},
    4: {'defect': (2.2, 0.70),  'sb': (83.0, 3.5), 'prod': (133, 9),  'rework': (2.4,  0.80)},
}

METRIC_LABELS = ['불량률(%)', '셋밸런스(%)', '생산량(units)', '재작업률(%)']
METRIC_KEYS   = ['defect', 'sb', 'prod', 'rework']

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 패턴별 시계열 생성 함수
# ─────────────────────────────────────────────
def make_flat(n=N_TIME, seed=None):
    rng = np.random.default_rng(seed)
    return np.clip(0.87 + rng.normal(0, 0.025, n), 0.5, 1.0)

def make_zigzag(n=N_TIME, seed=None):
    rng = np.random.default_rng(seed)
    base = np.array([0.94 if (i // 2) % 2 == 0 else 0.62 for i in range(n)])
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)

def make_concave(n=N_TIME, seed=None):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi, n)
    base = 0.88 - 0.38 * np.sin(x)
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)

def make_convex(n=N_TIME, seed=None):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi, n)
    base = 0.52 + 0.36 * np.sin(x)
    noise = rng.normal(0, 0.02, n)
    return np.clip(base + noise, 0.3, 1.0)

def make_irregular(n=N_TIME, seed=None):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0.70, 0.12, n), 0.3, 1.0)

PATTERN_GENERATORS = [make_flat, make_zigzag, make_concave, make_convex, make_irregular]


# ─────────────────────────────────────────────
# 라인별 패턴 할당 정의
# ─────────────────────────────────────────────
def get_line_pattern_sequence(line_idx):
    rng = np.random.default_rng(line_idx * 7 + 13)
    if line_idx < 6:
        n_flat = rng.integers(20, 28)
        n_other = N_DAYS - n_flat
        others = rng.choice([1, 4], size=n_other)
        seq = [0] * n_flat + list(others)
    elif line_idx < 12:
        n_zz = rng.integers(18, 26)
        n_other = N_DAYS - n_zz
        others = rng.choice([0, 2, 4], size=n_other)
        seq = [1] * n_zz + list(others)
    elif line_idx < 18:
        n_cc = rng.integers(18, 25)
        n_other = N_DAYS - n_cc
        others = rng.choice([3, 4, 0], size=n_other)
        seq = [2] * n_cc + list(others)
    elif line_idx < 24:
        n_cv = rng.integers(18, 25)
        n_other = N_DAYS - n_cv
        others = rng.choice([2, 4, 1], size=n_other)
        seq = [3] * n_cv + list(others)
    else:
        choices = [0, 1, 2, 3, 4]
        weights = rng.dirichlet(np.ones(5))
        seq = list(rng.choice(choices, size=N_DAYS, p=weights))
    rng.shuffle(seq)
    return seq[:N_DAYS]


# ─────────────────────────────────────────────
# 합성 데이터 생성
# ─────────────────────────────────────────────
def generate_data():
    print("  [1/7] 합성 데이터 생성 중...")
    all_series = []
    true_labels = []
    line_day_patterns = []
    for line_i in range(N_LINES):
        day_patterns = get_line_pattern_sequence(line_i)
        line_day_patterns.append(day_patterns)
        for day_j, pat in enumerate(day_patterns):
            seed = line_i * 100 + day_j
            ts = PATTERN_GENERATORS[pat](seed=seed)
            all_series.append(ts)
            true_labels.append(pat)
    X = np.array(all_series)
    true_labels = np.array(true_labels)
    line_day_matrix = np.array(line_day_patterns)
    return X, true_labels, line_day_matrix


# ─────────────────────────────────────────────
# DTW K-Means 군집화
# ─────────────────────────────────────────────
def run_clustering(X):
    print("  [2/7] DTW K-Means 군집화 수행 중 (약 1-2분 소요)...")
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(X)
    X_3d = X_norm.reshape(X_norm.shape[0], X_norm.shape[1], 1)
    model = TimeSeriesKMeans(
        n_clusters=N_CLUSTERS, metric='dtw',
        max_iter=20, random_state=42, n_jobs=1,
    )
    cluster_labels = model.fit_predict(X_3d)
    centroids = model.cluster_centers_
    return cluster_labels, centroids, X_norm


def map_clusters_to_patterns(cluster_labels, true_labels):
    print("  [3/7] 군집-패턴 매핑 중...")
    mapping = {}
    for c in range(N_CLUSTERS):
        mask = cluster_labels == c
        if mask.sum() == 0:
            mapping[c] = c
            continue
        votes = true_labels[mask]
        mapping[c] = int(np.bincount(votes).argmax())
    mapped = np.array([mapping[c] for c in cluster_labels])
    return mapping, mapped


# ─────────────────────────────────────────────
# 품질 지표 생성
# ─────────────────────────────────────────────
def generate_metrics(mapped_labels):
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
# Figure 1: 패턴 개요 (v01 동일)
# ─────────────────────────────────────────────
def plot_figure1(X, X_norm, cluster_labels, mapped_labels, centroids, mapping, metrics):
    print("  [4a/7] Figure 1 생성 중...")
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('생산 패턴 DTW 군집화 결과', fontsize=16, fontweight='bold', y=0.98)
    gs_outer = gridspec.GridSpec(3, 1, figure=fig, hspace=0.45, top=0.94, bottom=0.05)

    gs_row1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_outer[0], wspace=0.35)
    pat_to_cluster = {v: k for k, v in mapping.items()}
    for pat_idx in range(N_CLUSTERS):
        ax = fig.add_subplot(gs_row1[pat_idx])
        c_num = pat_to_cluster.get(pat_idx, pat_idx)
        mask = cluster_labels == c_num
        series_in_cluster = X_norm[mask]
        for ts in series_in_cluster:
            ax.plot(ts, color='grey', alpha=0.3, linewidth=0.8)
        centroid = centroids[c_num, :, 0]
        ax.plot(centroid, color=PATTERN_COLORS[pat_idx], linewidth=2.5, label='센트로이드')
        ax.set_title(f'{PATTERN_NAMES[pat_idx]}\n(n={mask.sum()})',
                     fontsize=9, fontweight='bold', color=PATTERN_COLORS[pat_idx])
        ax.set_xticks(TICK_IDX)
        ax.set_xticklabels(TICK_LABELS, rotation=45, fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel('달성률' if pat_idx == 0 else '', fontsize=8)
        ax.set_xlabel('시간', fontsize=7)
        ax.grid(True, alpha=0.3, linewidth=0.5)

    gs_row2 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.4)
    metric_means, metric_stds = {}, {}
    for key in METRIC_KEYS:
        means, stds = [], []
        for pat in range(N_CLUSTERS):
            m = METRIC_PARAMS[pat][key]
            means.append(m[0]); stds.append(m[1])
        metric_means[key] = means; metric_stds[key] = stds
    better_dir = {'defect': '\u2193', 'sb': '\u2191', 'prod': '\u2191', 'rework': '\u2193'}
    for m_idx, key in enumerate(METRIC_KEYS):
        ax = fig.add_subplot(gs_row2[m_idx])
        x = np.arange(N_CLUSTERS)
        ax.bar(x, metric_means[key], yerr=metric_stds[key],
               color=PATTERN_COLORS, alpha=0.85, capsize=4,
               error_kw={'elinewidth': 1.2, 'ecolor': 'black'})
        mean_all = np.mean(metric_means[key])
        ax.axhline(mean_all, color='black', linestyle='--', linewidth=1.0, alpha=0.6,
                   label=f'평균={mean_all:.1f}')
        ax.set_title(f'{METRIC_LABELS[m_idx]} {better_dir[key]}', fontsize=9, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([n[:3] for n in PATTERN_NAMES], rotation=30, fontsize=7)
        ax.legend(fontsize=7); ax.grid(True, axis='y', alpha=0.3)

    gs_row3 = gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=gs_outer[2])
    ax_radar = fig.add_subplot(gs_row3[0], polar=True)
    raw_means = np.array([[METRIC_PARAMS[p][k][0] for k in METRIC_KEYS] for p in range(N_CLUSTERS)])
    norm_means = raw_means.copy().astype(float)
    for col, key in enumerate(METRIC_KEYS):
        col_min, col_max = norm_means[:, col].min(), norm_means[:, col].max()
        rng_ = col_max - col_min if col_max != col_min else 1.0
        norm_means[:, col] = (norm_means[:, col] - col_min) / rng_
        if key in ('defect', 'rework'):
            norm_means[:, col] = 1.0 - norm_means[:, col]
    n_metrics = len(METRIC_KEYS)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist() + [0]
    radar_labels = ['불량률\n(반전)', '셋밸런스', '생산량', '재작업률\n(반전)']
    for pat in range(N_CLUSTERS):
        vals = norm_means[pat].tolist() + [norm_means[pat][0]]
        ax_radar.plot(angles, vals, color=PATTERN_COLORS[pat], linewidth=2, label=PATTERN_NAMES[pat])
        ax_radar.fill(angles, vals, color=PATTERN_COLORS[pat], alpha=0.15)
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(radar_labels, fontsize=9)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title('패턴별 품질 지표 종합 비교 (정규화, 높을수록 좋음)',
                        fontsize=11, fontweight='bold', pad=20)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
    save_path = os.path.join(OUTPUT_DIR, 'fig1_pattern_overview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# Figure 2: 라인별 분류 결과 (v01 동일)
# ─────────────────────────────────────────────
def plot_figure2(line_day_matrix, mapped_labels):
    print("  [4b/7] Figure 2 생성 중...")
    fig, axes = plt.subplots(2, 1, figsize=(20, 14), gridspec_kw={'height_ratios': [1, 1.2]})
    fig.suptitle('생산 라인별 패턴 분류 결과', fontsize=15, fontweight='bold', y=0.99)
    line_names = [f'LINE-{i+1:02d}' for i in range(N_LINES)]

    ax1 = axes[0]
    day_counts = np.zeros((N_LINES, N_CLUSTERS), dtype=int)
    for li in range(N_LINES):
        for d in range(N_DAYS):
            day_counts[li, line_day_matrix[li, d]] += 1
    lefts = np.zeros(N_LINES)
    for pat in range(N_CLUSTERS):
        vals = day_counts[:, pat]
        ax1.barh(line_names, vals, left=lefts, color=PATTERN_COLORS[pat],
                 label=PATTERN_NAMES[pat], alpha=0.85)
        for i, (v, l) in enumerate(zip(vals, lefts)):
            pct = v / N_DAYS * 100
            if pct >= 15:
                ax1.text(l + v / 2, i, f'{pct:.0f}%', ha='center', va='center',
                         fontsize=6.5, color='white', fontweight='bold')
        lefts += vals
    ax1.set_xlim(0, N_DAYS); ax1.set_xlabel('일수', fontsize=9)
    ax1.set_title('라인별 패턴 일수 분포', fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=8, ncol=5); ax1.invert_yaxis()
    ax1.grid(True, axis='x', alpha=0.3)

    ax2 = axes[1]
    cmap = mcolors.ListedColormap(PATTERN_COLORS)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    im = ax2.imshow(line_day_matrix, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
    date_labels = [f'D{d+1:02d}' for d in range(N_DAYS)]
    ax2.set_xticks(range(0, N_DAYS, 5))
    ax2.set_xticklabels([date_labels[i] for i in range(0, N_DAYS, 5)], rotation=45, fontsize=8)
    ax2.set_yticks(range(N_LINES)); ax2.set_yticklabels(line_names, fontsize=7)
    ax2.set_xlabel('날짜', fontsize=9); ax2.set_ylabel('생산 라인', fontsize=9)
    ax2.set_title('라인-일별 패턴 히트맵', fontsize=11, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax2, orientation='vertical', pad=0.02, ticks=[0,1,2,3,4])
    cbar.ax.set_yticklabels(PATTERN_NAMES, fontsize=8); cbar.set_label('패턴', fontsize=9)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'fig2_line_classification.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# Figure 3: 지표 요약 (v01 동일)
# ─────────────────────────────────────────────
def plot_figure3():
    print("  [4c/7] Figure 3 생성 중...")
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle('패턴별 품질 지표 상세 분석', fontsize=15, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.5, top=0.94, bottom=0.04, height_ratios=[1.5, 1])

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.6)
    n_metrics = len(METRIC_KEYS)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist() + [0]
    radar_labels = ['불량률\n(반전)', '셋밸런스', '생산량', '재작업률\n(반전)']
    raw_means = np.array([[METRIC_PARAMS[p][k][0] for k in METRIC_KEYS] for p in range(N_CLUSTERS)])
    norm_means = raw_means.copy().astype(float)
    for col, key in enumerate(METRIC_KEYS):
        col_min, col_max = norm_means[:, col].min(), norm_means[:, col].max()
        rng_ = col_max - col_min if col_max != col_min else 1.0
        norm_means[:, col] = (norm_means[:, col] - col_min) / rng_
        if key in ('defect', 'rework'):
            norm_means[:, col] = 1.0 - norm_means[:, col]

    for pat in range(N_CLUSTERS):
        ax = fig.add_subplot(gs_top[pat], polar=True)
        vals = norm_means[pat].tolist() + [norm_means[pat][0]]
        ax.plot(angles, vals, color=PATTERN_COLORS[pat], linewidth=2)
        ax.fill(angles, vals, color=PATTERN_COLORS[pat], alpha=0.35)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(radar_labels, fontsize=7)
        ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=5)
        ax.set_title(PATTERN_NAMES[pat], fontsize=9, fontweight='bold',
                     color=PATTERN_COLORS[pat], pad=10)

    ax_tbl = fig.add_subplot(gs[1]); ax_tbl.axis('off')
    col_headers = ['패턴'] + METRIC_LABELS
    table_data = []
    for pat in range(N_CLUSTERS):
        row = [PATTERN_NAMES[pat]]
        for key in METRIC_KEYS:
            m, s = METRIC_PARAMS[pat][key]
            row.append(f'{m:.1f} \u00b1 {s:.2f}')
        table_data.append(row)
    table = ax_tbl.table(cellText=table_data, colLabels=col_headers, cellLoc='center',
                         loc='center', bbox=[0.0, 0.0, 1.0, 1.0])
    table.auto_set_font_size(False); table.set_fontsize(9)
    for col in range(len(col_headers)):
        cell = table[(0, col)]
        cell.set_facecolor('#37474F'); cell.set_text_props(color='white', fontweight='bold')
    better_higher = {'sb': True, 'prod': True, 'defect': False, 'rework': False}
    for m_idx, key in enumerate(METRIC_KEYS):
        col_vals = [METRIC_PARAMS[p][key][0] for p in range(N_CLUSTERS)]
        best_pat  = int(np.argmax(col_vals) if better_higher[key] else np.argmin(col_vals))
        worst_pat = int(np.argmin(col_vals) if better_higher[key] else np.argmax(col_vals))
        for pat in range(N_CLUSTERS):
            cell = table[(pat + 1, m_idx + 1)]
            cell.set_facecolor(PATTERN_COLORS[pat]); cell.set_text_props(color='white')
            if pat == best_pat: cell.set_facecolor('#1B5E20')
            elif pat == worst_pat: cell.set_facecolor('#B71C1C')
    for pat in range(N_CLUSTERS):
        cell = table[(pat + 1, 0)]
        cell.set_facecolor(PATTERN_COLORS[pat]); cell.set_text_props(color='white', fontweight='bold')
    ax_tbl.set_title('패턴별 품질 지표 요약 (녹색=최고, 빨강=최저)', fontsize=10, fontweight='bold', pad=8)
    save_path = os.path.join(OUTPUT_DIR, 'fig3_metrics_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"    -> 저장: {save_path}")


# =============================================================
# [v02 신규] Hotelling T^2 이탈 감지 시스템
# =============================================================

def compute_hotelling_t2(X_norm, cluster_labels, mapping, alpha=0.01, n_pca=5):
    """
    각 군집별 PCA 기반 Hotelling T^2 통계량 및 UCL 계산

    Parameters:
        X_norm: 정규화된 시계열 (900, 56)
        cluster_labels: DTW 군집 레이블 (900,)
        mapping: 군집->패턴 매핑 dict
        alpha: 유의수준 (default 0.01)
        n_pca: PCA 축소 차원 수

    Returns:
        dict[cluster_num] -> {t2, ucl, anomaly_mask, ...}
    """
    print("  [5/7] Hotelling T^2 관리도 계산 중...")
    results = {}

    for c in range(N_CLUSTERS):
        mask = cluster_labels == c
        X_c = X_norm[mask]
        n, p_orig = X_c.shape

        if n <= n_pca + 1:
            print(f"    군집 {c} ({PATTERN_NAMES[mapping[c]]}): 데이터 부족 (n={n}), 스킵")
            results[c] = None
            continue

        # PCA 차원 축소
        n_comp = min(n_pca, n - 2, p_orig)
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X_c)

        # 평균 벡터 & 공분산 행렬
        mu = X_pca.mean(axis=0)
        S = np.cov(X_pca, rowvar=False)
        S += np.eye(n_comp) * 1e-8  # 정칙화
        S_inv = np.linalg.inv(S)

        # T^2 계산: T^2_i = (x_i - mu)^T S^{-1} (x_i - mu)
        diff = X_pca - mu
        t2 = np.array([d @ S_inv @ d for d in diff])

        # UCL: F-분포 기반
        # UCL = p(n-1)(n+1) / (n(n-p)) * F_{1-alpha}(p, n-p)
        p = n_comp
        f_crit = f_dist.ppf(1 - alpha, p, n - p)
        ucl = (p * (n - 1) * (n + 1)) / (n * (n - p)) * f_crit

        anomaly_mask = t2 > ucl
        pat_name = PATTERN_NAMES[mapping[c]]

        results[c] = {
            't2': t2,
            'ucl': ucl,
            'anomaly_mask': anomaly_mask,
            'n_anomalies': int(anomaly_mask.sum()),
            'n_total': n,
            'n_comp': n_comp,
            'explained_var': float(pca.explained_variance_ratio_.sum()),
            'pca': pca,
            'mu': mu,
            'S_inv': S_inv,
        }
        print(f"    군집 {c} ({pat_name}): n={n}, UCL={ucl:.2f}, "
              f"이탈={anomaly_mask.sum()}건, PCA 설명력={pca.explained_variance_ratio_.sum():.1%}")

    return results


def get_line_day_t2(cluster_labels, t2_results):
    """각 관측치(라인-일)의 T^2 값을 (30, 30) 행렬로 반환"""
    n_obs = len(cluster_labels)
    t2_all = np.zeros(n_obs)
    ucl_all = np.zeros(n_obs)
    anomaly_all = np.zeros(n_obs, dtype=bool)

    for c in range(N_CLUSTERS):
        res = t2_results[c]
        if res is None:
            continue
        mask = cluster_labels == c
        indices = np.where(mask)[0]
        t2_all[indices] = res['t2']
        ucl_all[indices] = res['ucl']
        anomaly_all[indices] = res['anomaly_mask']

    t2_matrix = t2_all.reshape(N_LINES, N_DAYS)
    ucl_matrix = ucl_all.reshape(N_LINES, N_DAYS)
    anomaly_matrix = anomaly_all.reshape(N_LINES, N_DAYS)

    return t2_matrix, ucl_matrix, anomaly_matrix


# ─────────────────────────────────────────────
# Figure 4: 클러스터별 Hotelling T^2 관리도
# ─────────────────────────────────────────────
def plot_figure4_t2_control(t2_results, cluster_labels, mapping):
    print("  [6a/7] Figure 4 생성 중 (T^2 관리도)...")
    fig = plt.figure(figsize=(20, 4 * N_CLUSTERS))
    fig.suptitle('클러스터별 Hotelling $T^2$ 관리도 -- 패턴 이탈 감지',
                 fontsize=16, fontweight='bold', y=0.995)

    gs = gridspec.GridSpec(N_CLUSTERS, 1, figure=fig, hspace=0.45,
                           top=0.96, bottom=0.03)

    for c in range(N_CLUSTERS):
        ax = fig.add_subplot(gs[c])
        pat = mapping[c]
        res = t2_results[c]

        if res is None:
            ax.text(0.5, 0.5, f'{PATTERN_NAMES[pat]}: 데이터 부족',
                    transform=ax.transAxes, ha='center', fontsize=12,
                    color=PATTERN_COLORS[pat])
            ax.set_frame_on(False)
            continue

        t2 = res['t2']
        ucl = res['ucl']
        n = len(t2)
        x = np.arange(n)

        # 정상/이탈 색상
        colors = np.where(res['anomaly_mask'], '#E74C3C', PATTERN_COLORS[pat])
        alphas = np.where(res['anomaly_mask'], 0.9, 0.6)

        bars = ax.bar(x, t2, color=colors, alpha=0.7, width=0.8, edgecolor='none')
        for i, (bar, is_anom) in enumerate(zip(bars, res['anomaly_mask'])):
            if is_anom:
                bar.set_alpha(0.9)
                bar.set_edgecolor('#E74C3C')
                bar.set_linewidth(1)

        # UCL 선
        ax.axhline(ucl, color='#E74C3C', linestyle='--', linewidth=2.5,
                   label=f'UCL = {ucl:.2f} ($\\alpha$=0.01)', zorder=3)

        # T^2 평균 선
        t2_mean = t2.mean()
        ax.axhline(t2_mean, color=PATTERN_COLORS[pat], linestyle=':', linewidth=1.5,
                   alpha=0.8, label=f'$T^2$ 평균 = {t2_mean:.2f}')

        # 이탈 포인트 마커
        anom_idx = np.where(res['anomaly_mask'])[0]
        if len(anom_idx) > 0:
            ax.scatter(anom_idx, t2[anom_idx], color='#E74C3C', s=40,
                       zorder=5, marker='v', label=f'이탈 감지 ({len(anom_idx)}건)')

        title = (f'{PATTERN_NAMES[pat]} (군집 {c}) | '
                 f'n={n}, 이탈={res["n_anomalies"]}건 ({res["n_anomalies"]/n*100:.1f}%), '
                 f'PCA {res["n_comp"]}차원 (설명력 {res["explained_var"]:.1%})')
        ax.set_title(title, fontsize=10, fontweight='bold', color=PATTERN_COLORS[pat])
        ax.set_ylabel('$T^2$ 통계량', fontsize=9)
        if c == N_CLUSTERS - 1:
            ax.set_xlabel('관측 인덱스 (라인-일 조합)', fontsize=9)
        ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_xlim(-0.5, n - 0.5)

    save_path = os.path.join(OUTPUT_DIR, 'fig4_hotelling_t2_control.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# Figure 5: T^2 이탈 히트맵 (30 라인 x 30 일)
# ─────────────────────────────────────────────
def plot_figure5_t2_heatmap(t2_matrix, anomaly_matrix, line_day_matrix):
    print("  [6b/7] Figure 5 생성 중 (T^2 히트맵)...")
    fig, axes = plt.subplots(2, 1, figsize=(18, 14),
                             gridspec_kw={'height_ratios': [1, 1]})
    fig.suptitle('라인-일별 Hotelling $T^2$ 이탈 분석',
                 fontsize=15, fontweight='bold', y=0.99)

    line_names = [f'LINE-{i+1:02d}' for i in range(N_LINES)]
    date_labels = [f'D{d+1:02d}' for d in range(N_DAYS)]

    # ── 상단: T^2 값 히트맵 ──
    ax1 = axes[0]
    im1 = ax1.imshow(t2_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')

    # 이탈 포인트 X 표시
    anom_y, anom_x = np.where(anomaly_matrix)
    if len(anom_y) > 0:
        ax1.scatter(anom_x, anom_y, marker='x', color='black', s=50,
                    linewidths=2, zorder=5, label=f'이탈 감지 ({len(anom_y)}건)')
        ax1.legend(fontsize=8, loc='upper right',
                   facecolor='white', edgecolor='gray', framealpha=0.9)

    ax1.set_xticks(range(0, N_DAYS, 5))
    ax1.set_xticklabels([date_labels[i] for i in range(0, N_DAYS, 5)], fontsize=8)
    ax1.set_yticks(range(N_LINES))
    ax1.set_yticklabels(line_names, fontsize=7)
    ax1.set_xlabel('날짜', fontsize=9); ax1.set_ylabel('생산 라인', fontsize=9)
    ax1.set_title('$T^2$ 통계량 히트맵 (X = 이탈 감지, 색상 강도 = $T^2$ 크기)',
                  fontsize=11, fontweight='bold')
    cbar1 = fig.colorbar(im1, ax=ax1, pad=0.02)
    cbar1.set_label('$T^2$ 값', fontsize=9)

    # ── 하단: 패턴 + 이탈 오버레이 ──
    ax2 = axes[1]
    display = line_day_matrix.copy().astype(float)
    display[anomaly_matrix] = 5  # 이탈 = 값 5

    colors_ext = PATTERN_COLORS + ['#E74C3C']
    cmap2 = mcolors.ListedColormap(colors_ext)
    bounds2 = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm2 = mcolors.BoundaryNorm(bounds2, cmap2.N)

    im2 = ax2.imshow(display, aspect='auto', cmap=cmap2, norm=norm2, interpolation='nearest')

    ax2.set_xticks(range(0, N_DAYS, 5))
    ax2.set_xticklabels([date_labels[i] for i in range(0, N_DAYS, 5)], fontsize=8)
    ax2.set_yticks(range(N_LINES))
    ax2.set_yticklabels(line_names, fontsize=7)
    ax2.set_xlabel('날짜', fontsize=9); ax2.set_ylabel('생산 라인', fontsize=9)
    ax2.set_title('패턴 분류 + 이탈 감지 오버레이 (빨강 = $T^2$ > UCL)',
                  fontsize=11, fontweight='bold')

    legend_elements = [mpatches.Patch(facecolor=PATTERN_COLORS[i], label=PATTERN_NAMES[i])
                       for i in range(N_CLUSTERS)]
    legend_elements.append(mpatches.Patch(facecolor='#E74C3C', label='이탈 감지'))
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=7, ncol=3,
               facecolor='white', edgecolor='gray', framealpha=0.9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'fig5_t2_heatmap.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> 저장: {save_path}")


# ─────────────────────────────────────────────
# 이탈 감지 보고서
# ─────────────────────────────────────────────
def print_anomaly_report(t2_results, t2_matrix, anomaly_matrix,
                         cluster_labels, mapping, line_day_matrix):
    print("\n" + "=" * 70)
    print("  Hotelling T^2 이탈 감지 보고서")
    print("=" * 70)

    total_anomalies = 0
    total_samples = 0

    for c in range(N_CLUSTERS):
        res = t2_results[c]
        if res is None:
            continue
        pat_name = PATTERN_NAMES[mapping[c]]
        print(f"\n  [{pat_name}] (군집 {c})")
        print(f"    샘플 수: {res['n_total']}, 이탈 건수: {res['n_anomalies']} "
              f"({res['n_anomalies']/res['n_total']*100:.1f}%)")
        print(f"    UCL: {res['ucl']:.2f}, PCA 차원: {res['n_comp']}, "
              f"설명력: {res['explained_var']:.1%}")
        print(f"    T^2 통계: 평균={res['t2'].mean():.2f}, "
              f"최대={res['t2'].max():.2f}, 중앙값={np.median(res['t2']):.2f}")

        if res['n_anomalies'] > 0:
            anom_idx = np.where(res['anomaly_mask'])[0]
            t2_vals = res['t2'][anom_idx]
            sorted_order = np.argsort(-t2_vals)
            print(f"    Top 이탈 (T^2 내림차순):")
            for rank, si in enumerate(sorted_order[:5]):
                global_idx = np.where(cluster_labels == c)[0][anom_idx[si]]
                line_i = global_idx // N_DAYS
                day_j = global_idx % N_DAYS
                print(f"      #{rank+1}: LINE-{line_i+1:02d} Day-{day_j+1:02d}, "
                      f"T^2={t2_vals[si]:.2f} (UCL 대비 {t2_vals[si]/res['ucl']:.1f}배)")

        total_anomalies += res['n_anomalies']
        total_samples += res['n_total']

    # 라인별 이탈 빈도 분석
    print(f"\n  {'='*50}")
    print(f"  라인별 이탈 빈도 (30일 기준)")
    print(f"  {'='*50}")
    line_anomaly_counts = anomaly_matrix.sum(axis=1)
    sorted_lines = np.argsort(-line_anomaly_counts)
    for li in sorted_lines:
        cnt = line_anomaly_counts[li]
        if cnt > 0:
            print(f"    LINE-{li+1:02d}: {cnt}건 / 30일 ({cnt/30*100:.1f}%)")

    print(f"\n  {'='*50}")
    print(f"  전체 요약")
    print(f"  {'='*50}")
    print(f"    총 관측: {total_samples}")
    print(f"    총 이탈: {total_anomalies}")
    print(f"    이탈률: {total_anomalies/total_samples*100:.1f}%")
    print(f"    이탈 라인 수: {(line_anomaly_counts > 0).sum()} / {N_LINES}")
    print("=" * 70)


# ─────────────────────────────────────────────
# 최종 요약 출력 (v01 동일)
# ─────────────────────────────────────────────
def print_summary(cluster_labels, mapped_labels, true_labels, mapping):
    print("\n" + "=" * 60)
    print("  군집화 결과 요약")
    print("=" * 60)
    print("\n[군집-패턴 매핑]")
    for c, p in mapping.items():
        count = (cluster_labels == c).sum()
        print(f"  군집 {c} -> {PATTERN_NAMES[p]} (n={count})")
    rows = []
    for pat in range(N_CLUSTERS):
        mask = mapped_labels == pat
        n = mask.sum()
        row = {'패턴': PATTERN_NAMES[pat], '샘플수': n,
               '비율(%)': f'{n / len(mapped_labels) * 100:.1f}'}
        for key, label in zip(METRIC_KEYS, METRIC_LABELS):
            m, s = METRIC_PARAMS[pat][key]
            row[label] = f'{m:.2f}\u00b1{s:.2f}'
        rows.append(row)
    df_summary = pd.DataFrame(rows)
    print("\n[패턴별 품질 지표 요약]")
    print(df_summary.to_string(index=False))
    accuracy = (mapped_labels == true_labels).mean() * 100
    print(f"\n[군집화 정확도 (매핑 후)]: {accuracy:.1f}%")
    print("=" * 60)
    return df_summary


# ─────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("  생산 패턴 시계열 군집화 분석 v02")
    print("  DTW K-Means + Hotelling T^2 이탈 감지 시스템")
    print("=" * 70)

    # [1] 데이터 생성
    X, true_labels, line_day_matrix = generate_data()
    print(f"  생성된 시계열: {X.shape[0]}개 ({N_LINES}라인 x {N_DAYS}일)")
    print(f"  시계열 길이: {X.shape[1]} 포인트 (07:30~16:40, 10분 간격)")

    # [2] DTW 군집화
    cluster_labels, centroids, X_norm = run_clustering(X)

    # [3] 군집-패턴 매핑
    mapping, mapped_labels = map_clusters_to_patterns(cluster_labels, true_labels)

    # [4] 품질 지표 생성
    metrics = generate_metrics(mapped_labels)

    # [5] Hotelling T^2 계산
    t2_results = compute_hotelling_t2(X_norm, cluster_labels, mapping)
    t2_matrix, ucl_matrix, anomaly_matrix = get_line_day_t2(cluster_labels, t2_results)

    # [6] 시각화 생성
    print("\n  시각화 생성 중...")
    plot_figure1(X, X_norm, cluster_labels, mapped_labels, centroids, mapping, metrics)
    plot_figure2(line_day_matrix, mapped_labels)
    plot_figure3()
    plot_figure4_t2_control(t2_results, cluster_labels, mapping)
    plot_figure5_t2_heatmap(t2_matrix, anomaly_matrix, line_day_matrix)

    # [7] 보고서 출력
    df_summary = print_summary(cluster_labels, mapped_labels, true_labels, mapping)
    print_anomaly_report(t2_results, t2_matrix, anomaly_matrix,
                         cluster_labels, mapping, line_day_matrix)

    print(f"\n  출력 파일 저장 위치: {OUTPUT_DIR}")
    print("  완료.\n")
