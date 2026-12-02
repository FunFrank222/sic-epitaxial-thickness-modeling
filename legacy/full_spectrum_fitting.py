#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的全谱拟合分析

功能: 使用改进的物理模型和优化算法进行全谱拟合
作者: AI助手
日期: 2025年

改进内容:
1. 更准确的薄膜干涉理论模型
2. 基线校正和背景扣除
3. 多参数拟合（厚度、折射率、基线）
4. 改进的参数估计方法
5. 更合理的参数约束范围
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize, differential_evolution
from scipy.signal import find_peaks, savgol_filter, detrend
from scipy.stats import linregress
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和数学符号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['figure.dpi'] = 100

class ImprovedFullSpectrumFitting:
    """
    改进的全谱拟合分析类
    
    主要改进:
    1. 更精确的薄膜干涉模型
    2. 自适应基线校正
    3. 多层优化策略
    4. 物理约束条件
    """
    
    def __init__(self, n_air=1.0, n_substrate=3.2):
        """
        初始化拟合参数
        
        参数:
        - n_air: 空气折射率，默认1.0
        - n_substrate: 衬底折射率，默认3.2（SiC）
        """
        self.n_air = n_air
        self.n_substrate = n_substrate
        
    def load_preprocessed_data(self, file_path):
        """
        加载并预处理光谱数据
        
        参数:
            file_path: 数据文件路径
        
        返回:
            dict: 包含处理后数据的字典，包括波数、反射率等
        """
        try:
            df = pd.read_excel(file_path)
            wavenumber = df.iloc[:, 0].values
            reflectance = df.iloc[:, 1].values
            
            # 数据清洗：移除无效值
            valid_mask = ~(np.isnan(wavenumber) | np.isnan(reflectance))
            wavenumber = wavenumber[valid_mask]
            reflectance = reflectance[valid_mask]
            
            # 反射率数值范围标准化
            if reflectance.max() > 1:
                reflectance = reflectance / 100.0
            
            # 按波数升序排列
            sort_idx = np.argsort(wavenumber)
            wavenumber = wavenumber[sort_idx]
            reflectance = reflectance[sort_idx]
            
            print(f"数据加载成功:")
            print(f"  数据点数: {len(wavenumber)}")
            print(f"  波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm⁻¹")
            print(f"  反射率范围: {reflectance.min():.3f} - {reflectance.max():.3f}")
            
            return {
                'wavenumber': wavenumber,
                'reflectance': reflectance,
                'original_reflectance': reflectance.copy()
            }
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None
    
    def preprocess_spectrum(self, wavenumber, reflectance):
        """
        光谱数据预处理，包括基线校正
        
        参数:
            wavenumber: 波数数组
            reflectance: 反射率数组
        
        返回:
            tuple: (处理后波数, 处理后反射率, 基线)
        """
        # 多项式基线校正处理
        try:
            # 选择光谱边缘点用于基线拟合
            edge_points = int(len(reflectance) * 0.1)  # 使用10%的边缘点
            edge_indices = np.concatenate([
                np.arange(edge_points),
                np.arange(len(reflectance) - edge_points, len(reflectance))
            ])
            
            # 二次多项式基线建模
            baseline_coeffs = np.polyfit(wavenumber[edge_indices], 
                                       reflectance[edge_indices], 2)
            baseline = np.polyval(baseline_coeffs, wavenumber)
            
            # 执行基线校正
            corrected_reflectance = reflectance - baseline + np.mean(baseline)
            
            print(f"基线校正完成:")
            print(f"  基线范围: {baseline.min():.4f} - {baseline.max():.4f}")
            print(f"  校正后反射率范围: {corrected_reflectance.min():.3f} - {corrected_reflectance.max():.3f}")
            
            return wavenumber, corrected_reflectance, baseline
            
        except Exception as e:
            print(f"基线校正失败，使用原始数据: {e}")
            return wavenumber, reflectance, np.zeros_like(reflectance)
    
    def theoretical_reflectance_improved(self, wavenumber, thickness, n_film, baseline_offset=0.0, amplitude=1.0):
        """
        改进的薄膜干涉理论反射率模型
        
        参数:
            wavenumber: 波数数组 (cm⁻¹)
            thickness: 薄膜厚度 (μm)
            n_film: 薄膜折射率
            baseline_offset: 基线偏移量
            amplitude: 干涉振幅因子
        
        返回:
            reflectance: 理论反射率数组
        """
        # 波数转换为波长 (μm)
        wavelength = 1.0 / (wavenumber * 1e-4)
        
        # 计算界面反射系数
        r01 = (self.n_air - n_film) / (self.n_air + n_film)
        r12 = (n_film - self.n_substrate) / (n_film + self.n_substrate)
        
        # 光程差相位因子（垂直入射）
        delta = 4 * np.pi * n_film * thickness / wavelength
        
        # 多光束干涉反射率计算
        numerator = r01**2 + r12**2 + 2*r01*r12*np.cos(delta)
        denominator = 1 + (r01*r12)**2 + 2*r01*r12*np.cos(delta)
        
        reflectance = amplitude * (numerator / denominator) + baseline_offset
        
        return reflectance
    
    def estimate_parameters_improved(self, wavenumber, reflectance):
        """
        改进的初始参数估计方法
        
        参数:
            wavenumber: 波数数组
            reflectance: 反射率数组
        
        返回:
            list: 初始参数估计 [厚度, 折射率, 基线偏移, 振幅]
        """
        print("\n执行改进参数估计...")
        
        # 步骤1：振幅和基线初步估计
        amplitude_est = (np.max(reflectance) - np.min(reflectance))
        baseline_est = np.min(reflectance)
        
        # 步骤2：峰值检测分析
        # 数据平滑处理以提高峰值检测精度
        if len(reflectance) > 100:
            window_length = min(51, len(reflectance)//10)
            if window_length % 2 == 0:
                window_length += 1
            smoothed = savgol_filter(reflectance, window_length, 3)
        else:
            smoothed = reflectance
        
        # 执行峰值检测
        prominence = amplitude_est * 0.1  # 峰值显著性阈值
        peaks, properties = find_peaks(smoothed, 
                                     prominence=prominence,
                                     distance=20)
        
        print(f"检测到 {len(peaks)} 个峰值")
        
        if len(peaks) >= 2:
            # 峰值间距统计分析
            peak_wavenumbers = wavenumber[peaks]
            intervals = np.diff(peak_wavenumbers)
            avg_interval = np.mean(intervals)
            
            # 基于干涉理论的参数估计
            # 薄膜干涉公式: Δν = 1/(2*n*d) (cm⁻¹)
            # 厚度计算: d = 1/(2*n*Δν*1e-4) (μm)
            
            # 材料折射率初值设定
            n_est = 2.4  # SiC的典型值
            thickness_est = 1.0 / (2 * n_est * avg_interval * 1e-4)
            
            # 参数合理性检查和调整
            if thickness_est > 50:  # 厚度过大时调整折射率
                n_est = 3.0
                thickness_est = 1.0 / (2 * n_est * avg_interval * 1e-4)
            elif thickness_est < 0.5:  # 厚度过小时调整折射率
                n_est = 2.0
                thickness_est = 1.0 / (2 * n_est * avg_interval * 1e-4)
            
            print(f"参数估计结果:")
            print(f"  平均峰值间距: {avg_interval:.1f} cm⁻¹")
            print(f"  估计厚度: {thickness_est:.2f} μm")
            print(f"  估计折射率: {n_est:.2f}")
            print(f"  估计振幅: {amplitude_est:.3f}")
            print(f"  估计基线: {baseline_est:.3f}")
            
            return [thickness_est, n_est, baseline_est, amplitude_est]
        else:
            print("峰值不足，使用默认参数")
            return [10.0, 2.4, baseline_est, amplitude_est]
    
    def fit_spectrum_improved(self, wavenumber, reflectance):
        """
        改进的多方法光谱拟合分析
        
        参数:
            wavenumber: 波数数组
            reflectance: 反射率数组
        
        返回:
            dict: 包含拟合参数和质量评估的结果字典
        """
        print(f"\n开始改进全谱拟合...")
        
        # 光谱数据预处理
        wn_proc, refl_proc, baseline = self.preprocess_spectrum(wavenumber, reflectance)
        
        # 初始参数估计
        initial_params = self.estimate_parameters_improved(wn_proc, refl_proc)
        
        results = []
        
        # 拟合方法1：约束最小二乘拟合
        print("\n方法1: 约束最小二乘拟合")
        try:
            def model_func(wn, thickness, n_film, baseline_offset, amplitude):
                return self.theoretical_reflectance_improved(wn, thickness, n_film, baseline_offset, amplitude)
            
            # 物理约束参数边界设定
            lower_bounds = [0.1, 1.5, -0.1, 0.1]  # [厚度, 折射率, 基线, 振幅]
            upper_bounds = [100.0, 4.5, 0.5, 2.0]
            
            popt1, pcov1 = curve_fit(
                model_func,
                wn_proc,
                refl_proc,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                maxfev=20000,
                method='trf'
            )
            
            thickness1, n_film1, baseline1, amplitude1 = popt1
            refl_fit1 = model_func(wn_proc, thickness1, n_film1, baseline1, amplitude1)
            
            # 拟合质量统计评估
            ss_res1 = np.sum((refl_proc - refl_fit1)**2)
            ss_tot1 = np.sum((refl_proc - np.mean(refl_proc))**2)
            r_squared1 = 1 - (ss_res1 / ss_tot1)
            rmse1 = np.sqrt(np.mean((refl_proc - refl_fit1)**2))
            
            # 参数不确定度分析
            param_errors = np.sqrt(np.diag(pcov1))
            
            result1 = {
                'method': '约束最小二乘',
                'thickness': thickness1,
                'n_film': n_film1,
                'baseline': baseline1,
                'amplitude': amplitude1,
                'thickness_error': param_errors[0],
                'n_film_error': param_errors[1],
                'r_squared': r_squared1,
                'rmse': rmse1,
                'reflectance_fit': refl_fit1,
                'success': True
            }
            
            results.append(result1)
            print(f"  厚度: {thickness1:.3f} ± {param_errors[0]:.3f} μm")
            print(f"  折射率: {n_film1:.3f} ± {param_errors[1]:.3f}")
            print(f"  R²: {r_squared1:.4f}, RMSE: {rmse1:.4f}")
            
        except Exception as e:
            print(f"  方法1失败: {e}")
        
        # 拟合方法2：改进差分进化全局优化
        print("\n方法2: 改进差分进化优化")
        try:
            def objective_func(params):
                thickness, n_film, baseline_offset, amplitude = params
                
                # 物理参数合理性检查
                if (thickness <= 0 or thickness > 100 or 
                    n_film <= 1.0 or n_film > 5.0 or
                    amplitude <= 0 or amplitude > 3.0):
                    return 1e10
                
                try:
                    refl_model = self.theoretical_reflectance_improved(
                        wn_proc, thickness, n_film, baseline_offset, amplitude)
                    
                    # 加权残差计算（峰值区域权重增强）
                    weights = np.ones_like(refl_proc)
                    peaks, _ = find_peaks(refl_proc, height=np.percentile(refl_proc, 75))
                    if len(peaks) > 0:
                        for peak in peaks:
                            start = max(0, peak - 10)
                            end = min(len(weights), peak + 10)
                            weights[start:end] *= 2.0
                    
                    residuals = (refl_proc - refl_model) * weights
                    return np.sum(residuals**2)
                    
                except:
                    return 1e10
            
            bounds = [(0.1, 100.0), (1.5, 4.5), (-0.1, 0.5), (0.1, 2.0)]
            
            result_de = differential_evolution(
                objective_func,
                bounds,
                seed=42,
                maxiter=500,
                popsize=20,
                atol=1e-8,
                tol=1e-8
            )
            
            if result_de.success:
                thickness2, n_film2, baseline2, amplitude2 = result_de.x
                refl_fit2 = self.theoretical_reflectance_improved(
                    wn_proc, thickness2, n_film2, baseline2, amplitude2)
                
                # 拟合质量统计评估
                ss_res2 = np.sum((refl_proc - refl_fit2)**2)
                ss_tot2 = np.sum((refl_proc - np.mean(refl_proc))**2)
                r_squared2 = 1 - (ss_res2 / ss_tot2)
                rmse2 = np.sqrt(np.mean((refl_proc - refl_fit2)**2))
                
                result2 = {
                    'method': '改进差分进化',
                    'thickness': thickness2,
                    'n_film': n_film2,
                    'baseline': baseline2,
                    'amplitude': amplitude2,
                    'r_squared': r_squared2,
                    'rmse': rmse2,
                    'reflectance_fit': refl_fit2,
                    'success': True
                }
                
                results.append(result2)
                print(f"  厚度: {thickness2:.3f} μm")
                print(f"  折射率: {n_film2:.3f}")
                print(f"  R²: {r_squared2:.4f}, RMSE: {rmse2:.4f}")
            else:
                print(f"  方法2失败: 优化未收敛")
                
        except Exception as e:
            print(f"  方法2失败: {e}")
        
        # 最佳结果选择与评估
        if results:
            # 物理合理性筛选：优先选择决定系数R²最高且物理参数合理的结果
            valid_results = [r for r in results if r['r_squared'] > -1.0 and 
                           0.1 < r['thickness'] < 100 and 1.5 < r['n_film'] < 4.5]
            
            if valid_results:
                best_result = max(valid_results, key=lambda x: x['r_squared'])
            else:
                best_result = max(results, key=lambda x: x['r_squared'])
            
            print(f"\n最佳拟合结果 ({best_result['method']}):")
            print(f"  厚度: {best_result['thickness']:.3f} μm")
            print(f"  折射率: {best_result['n_film']:.3f}")
            print(f"  基线偏移: {best_result['baseline']:.4f}")
            print(f"  振幅因子: {best_result['amplitude']:.3f}")
            print(f"  R²: {best_result['r_squared']:.4f}")
            print(f"  RMSE: {best_result['rmse']:.4f}")
            
            # 结果数据完整性补充
            best_result['wavenumber'] = wavenumber
            best_result['original_reflectance'] = reflectance
            best_result['processed_wavenumber'] = wn_proc
            best_result['processed_reflectance'] = refl_proc
            best_result['baseline_correction'] = baseline
            
            return best_result
        else:
            print("\n所有拟合方法都失败了")
            return {'success': False}
    
    def plot_improved_results(self, result, title="改进全谱拟合结果"):
        """
        绘制改进的全谱拟合分析结果图表
        
        参数:
        result : dict
            拟合结果字典，包含拟合参数和数据
        title : str, optional
            图表主标题，默认为"改进全谱拟合结果"
        
        返回:
        None
        """
        if not result['success']:
            print("拟合失败，无法绘制结果")
            return None
        
        fig = plt.figure(figsize=(18, 12))
        
        # 多子图布局设计：2×3网格布局优化显示效果
        gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)
        
        # 子图1：全谱拟合对比（占据整个第一行）
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(result['wavenumber'], result['original_reflectance'], 'b-', 
                linewidth=1, alpha=0.7, label='原始数据')
        ax1.plot(result['processed_wavenumber'], result['reflectance_fit'], 'r-', 
                linewidth=2, label='理论拟合')
        ax1.set_xlabel('波数 (cm$^{-1}$)')
        ax1.set_ylabel('反射率')
        ax1.set_title(f"全谱拟合结果\n厚度: {result['thickness']:.3f} μm, 折射率: {result['n_film']:.3f}, R2 = {result['r_squared']:.4f}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 子图2：预处理数据拟合对比
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(result['processed_wavenumber'], result['processed_reflectance'], 'g-', 
                linewidth=1.5, alpha=0.8, label='预处理数据')
        ax2.plot(result['processed_wavenumber'], result['reflectance_fit'], 'r-', 
                linewidth=2, label='理论拟合')
        ax2.set_xlabel('波数 (cm$^{-1}$)')
        ax2.set_ylabel('反射率')
        ax2.set_title('预处理数据拟合')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 子图3：基线校正过程展示
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(result['wavenumber'], result['original_reflectance'], 'b-', 
                linewidth=1, alpha=0.7, label='原始数据')
        ax3.plot(result['wavenumber'], result['baseline_correction'], 'k--', 
                linewidth=1.5, label='基线')
        ax3.plot(result['processed_wavenumber'], result['processed_reflectance'], 'g-', 
                linewidth=1.5, label='校正后')
        ax3.set_xlabel('波数 (cm$^{-1}$)')
        ax3.set_ylabel('反射率')
        ax3.set_title('基线校正')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 子图4：拟合残差分析
        ax4 = fig.add_subplot(gs[1, 2])
        residuals = result['processed_reflectance'] - result['reflectance_fit']
        ax4.plot(result['processed_wavenumber'], residuals, 'purple', linewidth=1)
        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax4.set_xlabel('波数 (cm$^{-1}$)')
        ax4.set_ylabel('残差')
        ax4.set_title(f'残差分析 (RMSE: {result["rmse"]:.4f})')
        ax4.grid(True, alpha=0.3)
        
        # 布局优化：2×3网格布局，拟合质量信息集成在主标题中
        # 避免子图过多导致的显示拥挤问题
        
        plt.suptitle(f'{title} - {result["method"]}', fontsize=16, fontweight='bold')
        
        # 高分辨率图像保存
        filename = f'改进全谱拟合结果_{title.replace(" ", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"图像已保存为: {filename}")
        
        plt.show()
        
        return fig

def analyze_with_improved_method():
    """
    使用改进全谱拟合方法批量分析所有数据集
    
    功能:
    - 批量处理多个预处理数据文件
    - 执行改进的全谱拟合分析
    - 生成详细的拟合结果图表
    - 保存拟合参数和详细数据
    - 汇总所有数据集的分析结果
    
    返回:
    list : 所有成功拟合的结果列表
    """
    print("改进全谱拟合分析")
    print("="*70)
    
    # 预处理数据文件路径配置
    data_files = {
        '附件1': 'SG平滑高频降噪结果/附件1_savgol_preprocessed.xlsx',
        '附件2': 'SG平滑高频降噪结果/附件2_savgol_preprocessed.xlsx',
        '附件3': 'SG平滑高频降噪结果/附件3_savgol_preprocessed.xlsx',
        '附件4': 'SG平滑高频降噪结果/附件4_savgol_preprocessed.xlsx'
    }
    
    results = []
    
    # 批量数据集分析处理
    for dataset_name, file_path in data_files.items():
        print(f"\n{'='*60}")
        print(f"分析 {dataset_name}")
        print(f"{'='*60}")
        
        # 改进拟合分析器初始化
        fitter = ImprovedFullSpectrumFitting()
        
        # 预处理数据加载
        data = fitter.load_preprocessed_data(file_path)
        
        if data is None:
            print(f"跳过 {dataset_name}：数据加载失败")
            continue
        
        # 改进全谱拟合分析执行
        result = fitter.fit_spectrum_improved(data['wavenumber'], data['reflectance'])
        
        if result['success']:
            result['dataset'] = dataset_name
            results.append(result)
            
            # 拟合结果可视化
            fitter.plot_improved_results(result, title=f"{dataset_name}_改进拟合")
            
            # 详细拟合数据保存
            detail_data = pd.DataFrame({
                '波数 (cm-1)': result['processed_wavenumber'],
                '预处理反射率': result['processed_reflectance'],
                '理论拟合反射率': result['reflectance_fit'],
                '残差': result['processed_reflectance'] - result['reflectance_fit']
            })
            
            summary_data = pd.DataFrame({
                '参数': ['厚度 (μm)', '折射率', '基线偏移', '振幅因子', 'R²', 'RMSE', '拟合方法'],
                '数值': [result['thickness'], result['n_film'], result['baseline'], 
                        result['amplitude'], result['r_squared'], result['rmse'], result['method']]
            })
            
            filename = f"{dataset_name}_改进全谱拟合详细结果.xlsx"
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                summary_data.to_excel(writer, sheet_name='拟合参数', index=False)
                detail_data.to_excel(writer, sheet_name='详细数据', index=False)
            
            print(f"详细结果已保存为: {filename}")
        else:
            print(f"{dataset_name} 拟合失败")
    
    # 批量分析结果汇总与统计
    if results:
        print(f"\n{'='*70}")
        print("改进全谱拟合结果汇总")
        print(f"{'='*70}")
        
        summary_data = []
        for result in results:
            summary_data.append({
                '数据集': result['dataset'],
                '厚度 (μm)': result['thickness'],
                '折射率': result['n_film'],
                '基线偏移': result['baseline'],
                '振幅因子': result['amplitude'],
                'R²': result['r_squared'],
                'RMSE': result['rmse'],
                '拟合方法': result['method']
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        # 拟合结果详细展示
        print("\n各数据集拟合结果:")
        for _, row in summary_df.iterrows():
            print(f"  {row['数据集']}:")
            print(f"    厚度: {row['厚度 (μm)']:.3f} μm")
            print(f"    折射率: {row['折射率']:.3f}")
            print(f"    拟合质量: R² = {row['R²']:.4f}, RMSE = {row['RMSE']:.4f}")
            print(f"    拟合方法: {row['拟合方法']}")
        
        # 高质量结果筛选与统计分析
        valid_results = summary_df[summary_df['R²'] > 0.5]  # 拟合质量阈值筛选
        
        if len(valid_results) > 0:
            print(f"\n高质量拟合结果统计 (R² > 0.5):")
            print(f"  厚度: {valid_results['厚度 (μm)'].mean():.3f} ± {valid_results['厚度 (μm)'].std():.3f} μm")
            print(f"  折射率: {valid_results['折射率'].mean():.3f} ± {valid_results['折射率'].std():.3f}")
            print(f"  平均R²: {valid_results['R²'].mean():.4f}")
            
            # 决定系数R²加权平均计算
            weights = valid_results['R²'] / valid_results['R²'].sum()
            weighted_thickness = (valid_results['厚度 (μm)'] * weights).sum()
            weighted_n = (valid_results['折射率'] * weights).sum()
            
            print(f"\n加权平均结果:")
            print(f"  推荐厚度: {weighted_thickness:.3f} μm")
            print(f"  推荐折射率: {weighted_n:.3f}")
        else:
            print(f"\n所有结果统计:")
            print(f"  厚度: {summary_df['厚度 (μm)'].mean():.3f} ± {summary_df['厚度 (μm)'].std():.3f} μm")
            print(f"  折射率: {summary_df['折射率'].mean():.3f} ± {summary_df['折射率'].std():.3f}")
        
        # 汇总结果Excel文件保存
        summary_df.to_excel('改进全谱拟合结果汇总.xlsx', index=False)
        print(f"\n汇总结果已保存为: 改进全谱拟合结果汇总.xlsx")
        
        return summary_df
    else:
        print("没有成功的拟合结果")
        return None

if __name__ == "__main__":
    results = analyze_with_improved_method()
    
    if results is not None:
        print("\n改进分析完成！")
        print("主要改进:")
        print("1. 基线校正和预处理")
        print("2. 更精确的物理模型")
        print("3. 多参数拟合优化")
        print("4. 改进的参数估计")
        print("5. 物理约束条件")
    else:
        print("\n分析失败，请检查数据和参数")