"""
합성 알파 샤프 계산기

합성 알파의 샤프 비율을 계산하고 시각화하는 도구입니다.

공식: SR_p = SR * sqrt(N / (1 + (N-1) * 평균_상관관계))

여기서:
- SR_p: 합성 알파의 샤프 비율
- SR: 개별 알파의 샤프 비율
- N: 전체 알파 개수
- 평균_상관관계: 알파들 간의 평균 상관관계

가정: 알파 상관관계가 일정한 경우
"""

import numpy as np
from typing import Tuple
import matplotlib.pyplot as plt
from matplotlib import cm
from nicegui import ui
import io
import base64


def calculate_composite_sharpe(
    individual_sharpe: float,
    num_alphas: int,
    avg_correlation: float
) -> float:
    """
    합성 알파의 샤프 비율을 계산합니다.
    
    Parameters
    ----------
    individual_sharpe : float
        개별 알파의 샤프 비율
    num_alphas : int
        전체 알파 개수 (N)
    avg_correlation : float
        알파들 간의 평균 상관관계
        
    Returns
    -------
    float
        합성 알파의 샤프 비율
        
    Examples
    --------
    >>> calculate_composite_sharpe(1.0, 5, 0.3)
    1.5075567229
    
    >>> calculate_composite_sharpe(1.5, 10, 0.2)
    2.8347335476
    """
    if num_alphas < 1:
        raise ValueError("알파 개수는 1 이상이어야 합니다.")
    
    if num_alphas == 1:
        return individual_sharpe
    
    # 공식: SR_p = SR * sqrt(N / (1 + (N-1) * 평균_상관관계))
    denominator = 1 + (num_alphas - 1) * avg_correlation
    
    if denominator <= 0:
        raise ValueError(
            f"분모가 0 이하입니다. "
            f"평균 상관관계가 너무 낮습니다: {avg_correlation}"
        )
    
    diversification_factor = np.sqrt(num_alphas / denominator)
    composite_sharpe = individual_sharpe * diversification_factor
    
    return composite_sharpe


def create_composite_sharpe_plots(
    individual_sharpe_range: Tuple[float, float] = (0.3, 1.2),
    num_alphas_range: Tuple[int, int] = (1, 50),
    avg_correlation_range: Tuple[float, float] = (0.0, 0.8),
    num_points: int = 100,
    contour_n: int = 20
) -> plt.Figure:
    """
    합성 알파 샤프 비율을 matplotlib Figure로 생성합니다.
    
    고정값: 개별샤프=0.7, 상관관계=0.4
    
    Parameters
    ----------
    individual_sharpe_range : Tuple[float, float]
        개별 알파 샤프 범위 (시작, 끝)
    num_alphas_range : Tuple[int, int]
        알파 개수 범위 (시작, 끝)
    avg_correlation_range : Tuple[float, float]
        평균 상관관계 범위 (시작, 끝)
    num_points : int
        각 차원당 시뮬레이션 포인트 수
    contour_n : int
        컨투어 플롯에 사용할 N 값
        
    Returns
    -------
    plt.Figure
        matplotlib Figure 객체
    """
    # 고정값
    FIXED_INDIVIDUAL_SHARPE = 0.7
    FIXED_CORRELATION = 0.4
    TARGET_SHARPE = 2.0
    
    # 한글 폰트 설정
    plt.rcParams['font.family'] = 'DejaVu Sans'
    import platform
    if platform.system() == 'Darwin':  # macOS
        plt.rcParams['font.family'] = 'AppleGothic'
    elif platform.system() == 'Windows':
        plt.rcParams['font.family'] = 'Malgun Gothic'
    elif platform.system() == 'Linux':
        plt.rcParams['font.family'] = 'NanumGothic'
    plt.rcParams['axes.unicode_minus'] = False
    
    # Figure 생성 (1행 2열)
    fig = plt.figure(figsize=(18, 7))
    fig.suptitle('합성 알파 샤프 비율 분석 (목표: 2.0)', fontsize=16, fontweight='bold', y=0.995)
    
    # 1. 알파 개수에 따른 합성 샤프 변화 (고정: 개별 샤프=0.7, 상관관계별)
    ax1 = plt.subplot(1, 2, 1)
    num_alphas_list = np.arange(
        num_alphas_range[0],
        num_alphas_range[1] + 1,
        1
    )
    
    # 다양한 상관관계에 대한 라인 추가
    correlation_levels = [0.0, 0.1, 0.2, 0.3, FIXED_CORRELATION]
    colors_corr = ['#440154', '#31688e', '#35b779', '#fde725', 'green']
    labels_corr = ['상관관계=0.0', '상관관계=0.1', '상관관계=0.2', '상관관계=0.3', f'상관관계={FIXED_CORRELATION}']
    
    for corr, color, label in zip(correlation_levels, colors_corr, labels_corr):
        composite_sharpes = np.array([
            calculate_composite_sharpe(FIXED_INDIVIDUAL_SHARPE, n, avg_correlation=corr)
            for n in num_alphas_list
        ])
        ax1.plot(num_alphas_list, composite_sharpes, '-', linewidth=2.5, marker='o', markersize=3, 
                color=color, label=label)
    
    ax1.axhline(y=1.5, color='orange', linestyle=':', linewidth=2, label='목표: 1.5')
    ax1.axhline(y=TARGET_SHARPE, color='r', linestyle='--', linewidth=2, label='목표: 2.0')
    
    # 목표 달성 지점 찾기 (기본 상관관계 0.4 기준)
    composite_sharpes_2 = np.array([
        calculate_composite_sharpe(FIXED_INDIVIDUAL_SHARPE, n, avg_correlation=FIXED_CORRELATION)
        for n in num_alphas_list
    ])
    target_n_idx = np.where(composite_sharpes_2 >= TARGET_SHARPE)[0]
    if len(target_n_idx) > 0:
        min_n_for_target = num_alphas_list[target_n_idx[0]]
        ax1.axvline(x=min_n_for_target, color='g', linestyle=':', linewidth=2, alpha=0.7)
        ax1.plot(min_n_for_target, TARGET_SHARPE, 'go', markersize=10, label=f'최소 N: {min_n_for_target}')
        ax1.annotate(f'최소 알파 개수\n{min_n_for_target}', 
                    xy=(min_n_for_target, TARGET_SHARPE),
                    xytext=(min_n_for_target + 5, TARGET_SHARPE + 0.1),
                    arrowprops=dict(arrowstyle='->', color='green'),
                    fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax1.set_xlabel('알파 개수 (N)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('합성 알파 샤프 비율', fontsize=11, fontweight='bold')
    ax1.set_title(f'알파 개수(N) 변화 (개별샤프={FIXED_INDIVIDUAL_SHARPE}, 상관관계별)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.5, 2.5])
    ax1.legend(loc='best', fontsize=9)
    
    # 통계 텍스트
    stats_text2 = f'평균: {np.mean(composite_sharpes_2):.3f}\n최대값: {np.max(composite_sharpes_2):.3f}\n목표 달성 비율: {len(target_n_idx)/len(composite_sharpes_2)*100:.1f}%'
    ax1.text(0.02, 0.98, stats_text2, transform=ax1.transAxes, fontsize=8,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # 2. 2D 컨투어 플롯: 개별 샤프 vs 상관관계 (N 선택 가능)
    ax2 = plt.subplot(1, 2, 2)
    
    sharpe_grid = np.linspace(individual_sharpe_range[0], individual_sharpe_range[1], 100)
    corr_grid = np.linspace(avg_correlation_range[0], avg_correlation_range[1], 100)
    sharpe_mesh, corr_mesh = np.meshgrid(sharpe_grid, corr_grid)
    
    composite_sharpe_grid = np.zeros_like(sharpe_mesh, dtype=float)
    for i in range(len(corr_grid)):
        for j in range(len(sharpe_grid)):
            composite_sharpe_grid[i, j] = calculate_composite_sharpe(
                sharpe_mesh[i, j], contour_n, corr_mesh[i, j]
            )
    
    # 컨투어 플롯
    contour_levels = np.arange(0.5, 2.6, 0.25)
    contour_filled = ax2.contourf(sharpe_mesh, corr_mesh, composite_sharpe_grid, 
                                 levels=contour_levels, cmap=cm.viridis, alpha=0.8)
    contour_lines = ax2.contour(sharpe_mesh, corr_mesh, composite_sharpe_grid,
                               levels=contour_levels, colors='black', linewidths=0.5, alpha=0.4)
    ax2.clabel(contour_lines, inline=True, fontsize=8, fmt='%.2f')
    
    # 합성 샤프 1.5 경계선 강조
    target_region_1_5 = composite_sharpe_grid >= 1.5
    if np.any(target_region_1_5):
        contour_1_5 = ax2.contour(sharpe_mesh, corr_mesh, composite_sharpe_grid,
                                   levels=[1.5], colors='orange', linewidths=2, linestyles=':')
        ax2.clabel(contour_1_5, inline=True, fontsize=10, fmt='목표: %.1f', colors='orange')
    
    # 합성 샤프 2.0 이상 영역 강조
    target_region = composite_sharpe_grid >= TARGET_SHARPE
    if np.any(target_region):
        # 목표 달성 경계선 (2.0 컨투어)
        target_contour = ax2.contour(sharpe_mesh, corr_mesh, composite_sharpe_grid,
                                    levels=[TARGET_SHARPE], colors='red', linewidths=3, linestyles='--')
        ax2.clabel(target_contour, inline=True, fontsize=10, fmt='목표: %.1f', colors='red')
    
    ax2.set_xlabel('개별 알파 샤프 비율', fontsize=11, fontweight='bold')
    ax2.set_ylabel('평균 상관관계', fontsize=11, fontweight='bold')
    ax2.set_title(f'합성 샤프 ≥ 2.0 영역 (N={contour_n})', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 컬러바 추가
    cbar = fig.colorbar(contour_filled, ax=ax2, label='합성 알파 샤프 비율', pad=0.02)
    cbar.ax.axhline(y=1.5, color='orange', linestyle=':', linewidth=2)
    cbar.ax.axhline(y=TARGET_SHARPE, color='red', linestyle='--', linewidth=2)
    cbar.ax.text(1.1, 1.5, '1.5', transform=cbar.ax.get_yaxis_transform(),
                fontsize=9, fontweight='bold', color='orange', va='center')
    cbar.ax.text(1.1, TARGET_SHARPE, '2.0', transform=cbar.ax.get_yaxis_transform(),
                fontsize=9, fontweight='bold', color='red', va='center')
    
    # 통계 정보 텍스트
    if np.any(target_region):
        target_area_pct = np.sum(target_region) / target_region.size * 100
        target_area_pct_1_5 = np.sum(target_region_1_5) / target_region_1_5.size * 100
        stats_text4 = f'목표 달성 영역 (≥2.0): {target_area_pct:.1f}%\n목표 달성 영역 (≥1.5): {target_area_pct_1_5:.1f}%'
    else:
        target_area_pct_1_5 = np.sum(target_region_1_5) / target_region_1_5.size * 100 if np.any(target_region_1_5) else 0
        stats_text4 = f'목표 달성 영역 (≥2.0): 0%\n목표 달성 영역 (≥1.5): {target_area_pct_1_5:.1f}%'
    
    ax2.text(0.02, 0.98, stats_text4, transform=ax2.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 레이아웃 조정: 그래프를 중앙에 배치
    plt.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.1, wspace=0.3)
    
    return fig


def launch_web_visualization(
    individual_sharpe_range: Tuple[float, float] = (0.3, 1.2),
    num_alphas_range: Tuple[int, int] = (1, 50),
    avg_correlation_range: Tuple[float, float] = (0.0, 0.8),
    num_points: int = 100,
    port: int = 8080
) -> None:
    """
    NiceGUI를 사용하여 웹 인터페이스로 합성 알파 샤프 비율을 시각화합니다.
    
    Parameters
    ----------
    individual_sharpe_range : Tuple[float, float]
        개별 알파 샤프 범위 (시작, 끝)
    num_alphas_range : Tuple[int, int]
        알파 개수 범위 (시작, 끝)
    avg_correlation_range : Tuple[float, float]
        평균 상관관계 범위 (시작, 끝)
    num_points : int
        각 차원당 시뮬레이션 포인트 수
    port : int
        웹 서버 포트 번호
    """
    @ui.page('/')
    def main_page():
        ui.page_title('합성 알파 샤프 계산기')
        
        with ui.header().classes('items-center justify-between'):
            ui.label('합성 알파 샤프 계산기').classes('text-2xl font-bold')
            ui.label('SR_p = SR * sqrt(N / (1 + (N-1) * 평균_상관관계))').classes('text-sm')
        
        with ui.column().classes('w-full p-4'):
            # N 값 선택 드롭다운
            with ui.row().classes('items-center gap-4 mb-2'):
                ui.label('컨투어 플롯 N 값:').classes('text-lg font-bold')
                n_select = ui.select(
                    options=[5, 10, 15, 20, 30, 50, 100],
                    value=20,
                    label='N 값 선택'
                ).classes('w-32')
            
            # 그래프 표시 영역
            plot_container = ui.column().classes('w-full')
            
            def show_plot():
                plot_container.clear()
                with plot_container:
                    fig = create_composite_sharpe_plots(
                        individual_sharpe_range=individual_sharpe_range,
                        num_alphas_range=num_alphas_range,
                        avg_correlation_range=avg_correlation_range,
                        num_points=num_points,
                        contour_n=n_select.value
                    )
                    # matplotlib figure를 이미지로 변환
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                    buf.seek(0)
                    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
                    buf.close()
                    plt.close(fig)
                    
                    ui.image(f'data:image/png;base64,{img_base64}').classes('w-full')
            
            # N 값 변경 시 그래프 업데이트
            n_select.on('update:model-value', show_plot)
            
            # 초기 그래프 표시
            show_plot()
    
    ui.run(port=port, title='합성 알파 샤프 계산기')


def simulate_composite_sharpe_scenarios(
    individual_sharpe: float,
    num_alphas: int,
    avg_correlation: float
) -> dict:
    """
    특정 시나리오에 대한 합성 알파 샤프를 계산하고 상세 정보를 반환합니다.
    
    Parameters
    ----------
    individual_sharpe : float
        개별 알파의 샤프 비율
    num_alphas : int
        전체 알파 개수
    avg_correlation : float
        평균 상관관계
        
    Returns
    -------
    dict
        계산 결과 및 메트릭
    """
    composite_sharpe = calculate_composite_sharpe(
        individual_sharpe, num_alphas, avg_correlation
    )
    
    diversification_factor = np.sqrt(num_alphas / (1 + (num_alphas - 1) * avg_correlation))
    
    return {
        'individual_sharpe': individual_sharpe,
        'num_alphas': num_alphas,
        'avg_correlation': avg_correlation,
        'composite_sharpe': composite_sharpe,
        'diversification_factor': diversification_factor,
        'sharpe_improvement': composite_sharpe / individual_sharpe if individual_sharpe != 0 else 0.0,
        'sharpe_improvement_pct': ((composite_sharpe / individual_sharpe - 1) * 100) if individual_sharpe != 0 else 0.0
    }


if __name__ in {"__main__", "__mp_main__"}:
    # 웹 인터페이스 실행
    launch_web_visualization(num_alphas_range=(1, 100), port=8080)


