#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
云环境专用 - 季节性分解特征提取脚本
- 适配 2C4G 腾讯云服务器
- 输入: data.parquet (需与本脚本同目录)
- 输出: /root/output/
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
from scipy.stats import shapiro
import os
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，防止绘图阻塞
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# === 核心配置 (已根据您的环境预设) ===
INPUT_PARQUET = "data.parquet"          # 输入文件名
OUTPUT_CSV = "/root/output/seasonal_features.csv"  # 输出文件路径
PLOT_ROAD_ID = None                     # 绘图道路ID (None=第一条)
N_JOBS = 2                              # 线程数 (匹配2核CPU)
MAX_POINTS_PER_ROAD = 20000             # 每条道路最大数据点数 (防OOM)

# 创建输出目录
os.makedirs("/root/output", exist_ok=True)

def compute_seasonal_stability(seasonal, period):
    """计算季节性稳定性"""
    n_cycles = len(seasonal) // period
    if n_cycles < 2:
        return np.nan
    seasonal_matrix = seasonal[:n_cycles * period].reshape(n_cycles, period)
    std_across_cycles = np.std(seasonal_matrix, axis=0)
    mean_std_across = np.mean(std_across_cycles)
    total_std = np.std(seasonal)
    if total_std == 0:
        return 1.0
    stability = 1 - (mean_std_across / total_std)
    return max(0.0, min(1.0, stability))

def autocorr_numpy(x, lag=1):
    """纯 NumPy 实现自相关"""
    if len(x) <= lag:
        return 0.0
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean()
    var = x.var()
    if var == 0:
        return 0.0
    x_centered = x - mean
    numerator = np.dot(x_centered[:-lag], x_centered[lag:])
    return numerator / (var * (len(x) - lag))

def process_single_road(args):
    """处理单条道路（用于多线程）"""
    lid, time_vals, tt_vals = args
    try:
        # --- 内存安全: 限制数据量 ---
        if len(tt_vals) > MAX_POINTS_PER_ROAD:
            # 取最近的 MAX_POINTS_PER_ROAD 个点
            time_vals = time_vals[-MAX_POINTS_PER_ROAD:]
            tt_vals = tt_vals[-MAX_POINTS_PER_ROAD:]

        tt_vals = tt_vals.astype(np.float32)
        series = pd.Series(tt_vals, index=pd.to_datetime(time_vals))
        series = series.sort_index().dropna()

        if len(series) < 720:
            return None

        # --- 执行STL分解 (仅日周期720) ---
        stl = STL(series, period=720, robust=True, seasonal=13, trend=None)
        res = stl.fit()
        V = series.values
        T = res.trend.values
        S = res.seasonal.values
        R = res.resid.values

        std_V = np.std(V)
        if std_V == 0:
            return None

        # ===== 趋势特征 =====
        T_clean = T[～np.isnan(T)]
        if len(T_clean) < 2:
            slope, trend_type = 0.0, "平稳"
        else:
            t_idx = np.arange(len(T_clean), dtype=np.float32)
            slope = np.polyfit(t_idx, T_clean, 1)[0]
            if slope > 0.01 * std_V:
                trend_type = "上升"
            elif slope < -0.01 * std_V:
                trend_type = "下降"
            else:
                trend_type = "平稳"
        T_strength = np.std(T[～np.isnan(T)]) / std_V

        # ===== 季节性特征 =====
        S_strength = np.std(S) / std_V
        S_peak = float(np.nanmax(S) - np.nanmin(S))
        peak_pos = int(np.nanargmax(S[:720]))
        S_stability = compute_seasonal_stability(S, 720)

        # ===== 残差特征 =====
        R_clean = R[～np.isnan(R)]
        R_strength = np.std(R_clean) / std_V if len(R_clean) > 0 else 0.0
        R_acf1 = autocorr_numpy(R_clean, lag=1) if len(R_clean) > 1 else 0.0
        R_sample = R_clean[:5000] if len(R_clean) > 5000 else R_clean
        p_norm = shapiro(R_sample)[1] if len(R_sample) >= 3 else np.nan

        return {
            'Road ID': lid,
            'T_strength_i': T_strength,
            'slope_i': slope,
            'trend_type_i': trend_type,
            'S_strength_i': S_strength,
            'P_main_i': 720,
            'S_peak_i': S_peak,
            'peak_pos_i': peak_pos,
            'S_stability_i': S_stability,
            'R_strength_i': R_strength,
            'R_acf1_i': R_acf1,
            'R_normality_i': p_norm
        }
    except Exception as e:
        # 记录错误但不中断主进程
        print(f"❌ Road ID {lid} 处理失败: {str(e)}")
        return None

def main():
    print("✅ 开始执行云环境任务...")
    print(f"📂 正在加载数据: {INPUT_PARQUET}")
    
    df = pd.read_parquet(INPUT_PARQUET)
    df['start_time'] = pd.to_datetime(df['time_interval'].str[1:20])
    df['travel_time'] = df['travel_time'].astype(np.float32)

    # 准备任务
    grouped = df.groupby('link_ID')
    tasks = [(lid, group['start_time'].values, group['travel_time'].values) for lid, group in grouped]
    print(f"🔍 共发现 {len(tasks)} 条道路，使用 {N_JOBS} 线程并行处理...")

    all_features = []
    # 使用 ThreadPoolExecutor (更适合 I/O + C扩展混合任务)
    with ThreadPoolExecutor(max_workers=N_JOBS) as executor:
        futures = [executor.submit(process_single_road, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            result = future.result()
            if result is not None:
                all_features.append(result)

    # 保存结果
    if all_features:
        feature_df = pd.DataFrame(all_features)
        feature_df.to_csv(OUTPUT_CSV, sep=';', index=False, float_format='%.6f')
        print(f"\n🎉 特征已成功保存至: {OUTPUT_CSV}")
        
        # --- 非阻塞式绘图 ---
        first_lid = all_features[0]['Road ID']
        mask = df['link_ID'] == first_lid
        sample_group = df[mask].set_index('start_time')['travel_time'].sort_index().dropna()
        sample_group = sample_group.tail(15000).astype(np.float32)
        stl = STL(sample_group, period=720, robust=True, seasonal=13, trend=None)
        result = stl.fit()
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        axes[0].plot(sample_group.index, sample_group.values, color='black', linewidth=0.8)
        axes[0].set_ylabel('Travel Time')
        axes[0].set_title(f'Road ID: {first_lid} - Seasonal Decomposition')
        axes[1].plot(result.trend, color='tab:blue')
        axes[1].set_ylabel('Trend')
        n_show = min(1440, len(result.seasonal))
        axes[2].plot(result.seasonal[:n_show], color='tab:orange')
        axes[2].set_ylabel('Seasonal')
        axes[3].plot(result.resid[:n_show], color='tab:red', alpha=0.7)
        axes[3].set_ylabel('Residual')
        for ax in axes:
            ax.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plot_path = f"/root/output/seasonal_decomposition_{first_lid}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)  # 关闭图形，释放内存
        print(f"📊 分解图已保存: {plot_path}")
    else:
        print("\n⚠️ 未提取到任何有效特征")

if __name__ == "__main__":
    main()
