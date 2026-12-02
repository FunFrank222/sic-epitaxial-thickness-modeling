#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
碳化硅多光束干涉精确修正算法

基于分析结果，碳化硅样品存在显著多光束干涉现象：
- 附件1和附件2都满足4/5个多光束干涉条件
- 需要使用更精确的多光束干涉模型进行厚度修正

本文件实现：
1. 精确的多光束干涉理论模型
2. 基于Fabry-Perot干涉的厚度修正算法
3. 考虑高阶反射项的影响
4. 提供修正后的精确厚度计算结果

作者：AI助手
日期：2025年
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, curve_fit
from scipy.signal import find_peaks, savgol_filter
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

class SiCPreciseMultiBeamCorrector:
    """
    碳化硅精确多光束干涉修正器
    """
    
    def __init__(self):
        self.results = {}
        self.c = 2.998e8  # 光速
        
        # 碳化硅材料参数（红外区域）
        self.n_sic = 2.65  # 碳化硅折射率
        self.n_air = 1.0   # 空气折射率
        
        # 计算界面反射率
        self.R_air_sic = ((self.n_air - self.n_sic) / (self.n_air + self.n_sic))**2
        self.R_sic_sub = 0.31  # 假设碳化硅-衬底界面反射率（类似硅）
        
        print(f"材料参数初始化:")
        print(f"  碳化硅折射率: {self.n_sic}")
        print(f"  空气-SiC界面反射率: {self.R_air_sic:.4f}")
        print(f"  SiC-衬底界面反射率: {self.R_sic_sub:.4f}")
    
    def load_excel_data(self, filepath):
        """
        加载Excel格式的光谱数据
        """
        try:
            df = pd.read_excel(filepath)
            
            if len(df.columns) >= 2:
                wavenumber = df.iloc[:, 0].values
                reflectance = df.iloc[:, 1].values
                
                # 数据清洗
                valid_mask = ~(np.isnan(wavenumber) | np.isnan(reflectance))
                wavenumber = wavenumber[valid_mask]
                reflectance = reflectance[valid_mask]
                
                wavenumber = pd.to_numeric(wavenumber, errors='coerce')
                reflectance = pd.to_numeric(reflectance, errors='coerce')
                
                valid_mask = ~(np.isnan(wavenumber) | np.isnan(reflectance))
                wavenumber = wavenumber[valid_mask]
                reflectance = reflectance[valid_mask]
                
                # 排序并选择有效范围
                sort_idx = np.argsort(wavenumber)
                wavenumber = wavenumber[sort_idx]
                reflectance = reflectance[sort_idx]
                
                # 选择红外有效范围
                valid_range = (wavenumber >= 400) & (wavenumber <= 4000)
                wavenumber = wavenumber[valid_range]
                reflectance = reflectance[valid_range]
                
                return wavenumber, reflectance
            else:
                return None, None
                
        except Exception as e:
            print(f"读取Excel文件失败: {e}")
            return None, None
    
    def fabry_perot_model(self, wavenumber, thickness, n_layer=None, R1=None, R2=None):
        """
        精确的Fabry-Perot多光束干涉模型
        
        参数:
        wavenumber: 波数 (cm^-1)
        thickness: 厚度 (μm)
        n_layer: 外延层折射率
        R1: 上界面反射率
        R2: 下界面反射率
        """
        if n_layer is None:
            n_layer = self.n_sic
        if R1 is None:
            R1 = self.R_air_sic
        if R2 is None:
            R2 = self.R_sic_sub
        
        # 计算相位差
        # δ = 4πn*d*ν̃ (对于垂直入射)
        delta = 4 * np.pi * n_layer * thickness * 1e-4 * wavenumber
        
        # Fabry-Perot透射函数
        # T = (1-R1)(1-R2) / [1 + R1*R2 - 2*sqrt(R1*R2)*cos(δ)]
        numerator = (1 - R1) * (1 - R2)
        denominator = 1 + R1 * R2 - 2 * np.sqrt(R1 * R2) * np.cos(delta)
        
        transmittance = numerator / denominator
        
        # 反射率 R = 1 - T (忽略吸收)
        reflectance = 1 - transmittance
        
        return reflectance
    
    def enhanced_peak_detection(self, wavenumber, reflectance):
        """
        增强的峰值检测算法（专门针对多光束干涉）
        优化版本：严格控制峰值数量在个位数内
        """
        print("\n=== 增强峰值检测分析（优化版）===")
        
        # 多级平滑处理
        # 第一级：轻微平滑去除高频噪声
        smooth1 = savgol_filter(reflectance, window_length=9, polyorder=2)
        
        # 第二级：中等平滑识别主要峰值
        smooth2 = savgol_filter(reflectance, window_length=21, polyorder=3)
        
        # 确定有效分析区域
        total_points = len(wavenumber)
        start_idx = int(0.1 * total_points)  # 缩小边界区域
        end_idx = int(0.85 * total_points)   # 避免边界效应
        
        effective_wavenumber = wavenumber[start_idx:end_idx]
        effective_reflectance = smooth1[start_idx:end_idx]
        
        print(f"有效分析区域: {effective_wavenumber[0]:.1f} - {effective_wavenumber[-1]:.1f} cm$^{{-1}}$")
        
        # 统计参数计算
        mean_val = np.mean(effective_reflectance)
        std_val = np.std(effective_reflectance)
        median_val = np.median(effective_reflectance)
        q75 = np.percentile(effective_reflectance, 75)
        q90 = np.percentile(effective_reflectance, 90)
        
        # 自适应阈值策略（更宽松的设置）
        data_range = np.max(effective_reflectance) - np.min(effective_reflectance)
        
        # 基础阈值策略（降低阈值）
        threshold_candidates = [
            mean_val + 0.3 * std_val,  # 降低标准差倍数
            q75 + 0.1 * (q90 - q75),   # 降低分位数阈值
            median_val + 0.2 * std_val, # 降低中位数阈值
            np.min(effective_reflectance) + 0.4 * data_range  # 降低范围阈值
        ]
        
        # 选择较低的阈值（更容易检测到峰值）
        height_threshold = np.min(threshold_candidates)
        
        print(f"峰值检测阈值: {height_threshold:.4f}")
        print(f"数据统计: 均值={mean_val:.3f}, 标准差={std_val:.3f}, 范围={data_range:.3f}")
        
        # 多轮峰值检测策略
        all_peaks_found = []
        
        # 第一轮：宽松检测
        print(f"第一轮检测 - 阈值: {height_threshold:.4f}")
        peaks1, props1 = find_peaks(
            effective_reflectance,
            height=height_threshold,
            distance=20,  # 降低最小距离
            prominence=0.01,  # 降低显著性要求
            width=1,  # 降低最小宽度
        )
        print(f"第一轮检测到峰值: {len(peaks1)} 个")
        if len(peaks1) > 0:
            all_peaks_found.append(peaks1)
        
        # 第二轮：如果峰值太少，进一步降低阈值
        if len(peaks1) < 5:  # 提高触发条件
            lower_threshold = height_threshold * 0.7  # 更大幅度降低
            print(f"第二轮检测 - 阈值: {lower_threshold:.4f}")
            peaks2, props2 = find_peaks(
                effective_reflectance,
                height=lower_threshold,
                distance=15,  # 进一步降低距离
                prominence=0.005,  # 进一步降低显著性
                width=1
            )
            print(f"第二轮检测到峰值: {len(peaks2)} 个")
            if len(peaks2) > 0:
                all_peaks_found.append(peaks2)
        
        # 第三轮：如果仍然峰值太少，使用最宽松设置
        total_found = sum(len(p) for p in all_peaks_found) if all_peaks_found else 0
        if total_found < 3:
            minimal_threshold = np.min(effective_reflectance) + 0.05 * data_range  # 进一步降低
            print(f"第三轮检测 - 阈值: {minimal_threshold:.4f}")
            peaks3, props3 = find_peaks(
                effective_reflectance,
                height=minimal_threshold,
                distance=8,  # 更小距离
                prominence=0.0001  # 极小显著性
            )
            print(f"第三轮检测到峰值: {len(peaks3)} 个")
            if len(peaks3) > 0:
                all_peaks_found.append(peaks3)
        
        # 第四轮：最后尝试，只使用高度阈值
        total_found = sum(len(p) for p in all_peaks_found) if all_peaks_found else 0
        if total_found < 2:
            ultra_low_threshold = np.percentile(effective_reflectance, 60)  # 使用60%分位数
            print(f"第四轮检测 - 阈值: {ultra_low_threshold:.4f}")
            peaks4, props4 = find_peaks(
                effective_reflectance,
                height=ultra_low_threshold,
                distance=5
            )
            print(f"第四轮检测到峰值: {len(peaks4)} 个")
            if len(peaks4) > 0:
                all_peaks_found.append(peaks4)
        
        # 合并所有检测到的峰值
        if all_peaks_found:
            # 合并所有峰值数组
            peaks_primary = np.unique(np.concatenate(all_peaks_found))
            # 重新计算properties
            final_threshold = lower_threshold if len(peaks1) < 3 else height_threshold
            peaks_primary, props_primary = find_peaks(
                effective_reflectance,
                height=final_threshold,
                distance=25
            )
        else:
            peaks_primary = np.array([])
            props_primary = {'prominences': np.array([])}
        
        # 峰值质量评分系统
        peak_scores = []
        valid_peaks = []
        valid_wavenumbers = []
        valid_heights = []
        
        for peak_idx in peaks_primary:
            if peak_idx < 15 or peak_idx >= len(effective_reflectance) - 15:
                continue
            
            peak_height = effective_reflectance[peak_idx]
            peak_wavenumber = effective_wavenumber[peak_idx]
            
            # 多重质量检查
            # 1. 局部最大性检查（扩大窗口）
            local_window = effective_reflectance[max(0, peak_idx-10):min(len(effective_reflectance), peak_idx+11)]
            is_local_max = peak_height == np.max(local_window)
            
            # 2. 峰值尖锐度检查
            left_val = effective_reflectance[peak_idx-5] if peak_idx >= 5 else peak_height
            right_val = effective_reflectance[peak_idx+5] if peak_idx < len(effective_reflectance)-5 else peak_height
            sharpness = peak_height - max(left_val, right_val)
            
            # 3. 峰值相对高度
            relative_height = (peak_height - mean_val) / std_val
            
            # 4. 峰值显著性（prominence）
            peak_position = np.where(peaks_primary == peak_idx)[0]
            if (len(peak_position) > 0 and 
                'prominences' in props_primary and 
                len(props_primary['prominences']) > peak_position[0]):
                prominence = props_primary['prominences'][peak_position[0]]
            else:
                prominence = 0.0
            
            # 综合评分（更宽松的标准）
            score = 0
            if is_local_max:
                score += 2  # 降低权重
            if sharpness > 0.005:  # 大幅降低阈值
                score += 2
            if relative_height > 0.3:  # 大幅降低阈值
                score += 2
            if prominence > 0.01:  # 大幅降低阈值
                score += 2
            if peak_height > np.percentile(effective_reflectance, 70):  # 降低分位数
                score += 1
            
            # 只保留基本质量峰值
            if score >= 2:  # 大幅降低评分阈值
                peak_scores.append(score)
                valid_peaks.append(peak_idx)
                valid_wavenumbers.append(peak_wavenumber)
                valid_heights.append(peak_height)
        
        # 如果峰值仍然过多，选择评分最高的前8个
        if len(valid_peaks) > 8:
            # 按评分排序，选择前8个
            sorted_indices = np.argsort(peak_scores)[::-1][:8]
            valid_peaks = [valid_peaks[i] for i in sorted_indices]
            valid_wavenumbers = [valid_wavenumbers[i] for i in sorted_indices]
            valid_heights = [valid_heights[i] for i in sorted_indices]
            peak_scores = [peak_scores[i] for i in sorted_indices]
            
            # 按波数重新排序
            sort_by_wavenumber = np.argsort(valid_wavenumbers)
            valid_peaks = [valid_peaks[i] for i in sort_by_wavenumber]
            valid_wavenumbers = [valid_wavenumbers[i] for i in sort_by_wavenumber]
            valid_heights = [valid_heights[i] for i in sort_by_wavenumber]
            peak_scores = [peak_scores[i] for i in sort_by_wavenumber]
        
        valid_peaks = np.array(valid_peaks)
        valid_wavenumbers = np.array(valid_wavenumbers)
        valid_heights = np.array(valid_heights)
        
        print(f"检测到有效峰值: {len(valid_peaks)} 个")
        
        if len(valid_peaks) > 0:
            print(f"峰值位置: {[f'{wn:.1f}' for wn in valid_wavenumbers]} cm$^{{-1}}$")
            print(f"峰值高度: {[f'{h:.3f}' for h in valid_heights]}")
            print(f"峰值评分: {peak_scores}")
        
        return {
            'peaks': valid_peaks,
            'peak_wavenumbers': valid_wavenumbers,
            'peak_heights': valid_heights,
            'effective_range': (start_idx, end_idx),
            'smoothed_data': smooth1,
            'peak_scores': peak_scores
        }
    
    def fit_fabry_perot_model(self, wavenumber, reflectance, initial_thickness):
        """
        拟合Fabry-Perot模型获得精确厚度
        """
        print("\n=== Fabry-Perot模型拟合 ===")
        
        def model_func(wavenumber, thickness, R2_fit):
            return self.fabry_perot_model(wavenumber, thickness, 
                                        n_layer=self.n_sic, 
                                        R1=self.R_air_sic, 
                                        R2=R2_fit)
        
        try:
            # 参数初始值和边界
            p0 = [initial_thickness, self.R_sic_sub]
            bounds = ([initial_thickness * 0.5, 0.1], [initial_thickness * 2.0, 0.8])
            
            # 拟合模型
            popt, pcov = curve_fit(
                model_func, 
                wavenumber, 
                reflectance, 
                p0=p0, 
                bounds=bounds,
                maxfev=5000
            )
            
            fitted_thickness, fitted_R2 = popt
            
            # 计算拟合质量
            fitted_reflectance = model_func(wavenumber, fitted_thickness, fitted_R2)
            r_squared = 1 - np.sum((reflectance - fitted_reflectance)**2) / np.sum((reflectance - np.mean(reflectance))**2)
            rmse = np.sqrt(np.mean((reflectance - fitted_reflectance)**2))
            
            # 参数不确定度
            param_errors = np.sqrt(np.diag(pcov))
            thickness_error = param_errors[0]
            
            print(f"拟合结果:")
            print(f"  拟合厚度: {fitted_thickness:.3f} ± {thickness_error:.3f} μm")
            print(f"  拟合R2: {fitted_R2:.4f} ± {param_errors[1]:.4f}")
            print(f"  R²: {r_squared:.4f}")
            print(f"  RMSE: {rmse:.4f}")
            
            return {
                'fitted_thickness': fitted_thickness,
                'thickness_error': thickness_error,
                'fitted_R2': fitted_R2,
                'r_squared': r_squared,
                'rmse': rmse,
                'fitted_reflectance': fitted_reflectance
            }
            
        except Exception as e:
            print(f"模型拟合失败: {e}")
            return None
    
    def calculate_precise_thickness(self, wavenumber, reflectance, peak_info):
        """
        计算精确的厚度（结合峰值检测和模型拟合）
        """
        print("\n=== 精确厚度计算 ===")
        
        if peak_info is None or len(peak_info['peak_wavenumbers']) < 2:
            print("峰值数量不足，无法计算厚度")
            return None
        
        peak_wavenumbers = peak_info['peak_wavenumbers']
        
        # 方法1：基于峰间距的初步估计
        intervals = np.diff(peak_wavenumbers)
        
        # 去除异常值
        if len(intervals) > 2:
            q1, q3 = np.percentile(intervals, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            valid_intervals = intervals[(intervals >= lower_bound) & (intervals <= upper_bound)]
        else:
            valid_intervals = intervals
        
        if len(valid_intervals) == 0:
            print("没有有效的峰间距")
            return None
        
        avg_interval = np.mean(valid_intervals)
        std_interval = np.std(valid_intervals) if len(valid_intervals) > 1 else 0
        
        # 初步厚度估计（双光束模型）
        thickness_initial = 1 / (2 * self.n_sic * avg_interval) * 10000  # μm
        
        print(f"初步厚度估计:")
        print(f"  有效峰间距: {len(valid_intervals)} 个")
        print(f"  平均峰间距: {avg_interval:.4f} cm$^{{-1}}$")
        print(f"  峰间距标准差: {std_interval:.4f} cm$^{{-1}}$")
        print(f"  初步厚度: {thickness_initial:.3f} μm")
        
        # 方法2：Fabry-Perot模型拟合
        fit_result = self.fit_fabry_perot_model(wavenumber, reflectance, thickness_initial)
        
        if fit_result is not None:
            # 使用拟合结果作为最终厚度
            final_thickness = fit_result['fitted_thickness']
            final_uncertainty = fit_result['thickness_error']
            
            # 计算修正幅度
            correction = abs(final_thickness - thickness_initial)
            correction_percent = correction / thickness_initial * 100
            
            print(f"\n最终结果:")
            print(f"  精确厚度: {final_thickness:.3f} ± {final_uncertainty:.3f} μm")
            print(f"  修正幅度: {correction:.3f} μm ({correction_percent:.2f}%)")
            print(f"  拟合质量: R² = {fit_result['r_squared']:.4f}")
            
            return {
                'initial_thickness': thickness_initial,
                'final_thickness': final_thickness,
                'thickness_uncertainty': final_uncertainty,
                'correction_amount': correction,
                'correction_percent': correction_percent,
                'fit_quality': fit_result['r_squared'],
                'fit_result': fit_result,
                'peak_analysis': {
                    'num_peaks': len(valid_intervals),
                    'avg_interval': avg_interval,
                    'std_interval': std_interval
                }
            }
        else:
            # 如果拟合失败，使用峰间距方法
            thickness_uncertainty = thickness_initial * (std_interval / avg_interval) if avg_interval > 0 else 0
            
            print(f"\n最终结果（峰间距方法）:")
            print(f"  计算厚度: {thickness_initial:.3f} ± {thickness_uncertainty:.3f} μm")
            
            return {
                'initial_thickness': thickness_initial,
                'final_thickness': thickness_initial,
                'thickness_uncertainty': thickness_uncertainty,
                'correction_amount': 0.0,
                'correction_percent': 0.0,
                'fit_quality': 0.0,
                'fit_result': None,
                'peak_analysis': {
                    'num_peaks': len(valid_intervals),
                    'avg_interval': avg_interval,
                    'std_interval': std_interval
                }
            }
    
    def analyze_sample(self, filepath, sample_name):
        """
        分析单个样品
        """
        print(f"\n{'='*80}")
        print(f"精确分析样品: {sample_name}")
        print(f"文件路径: {filepath}")
        print(f"{'='*80}")
        
        # 加载数据
        wavenumber, reflectance = self.load_excel_data(filepath)
        
        if wavenumber is None or reflectance is None:
            print(f"样品 {sample_name} 数据加载失败")
            return
        
        print(f"数据加载成功:")
        print(f"  数据点数: {len(wavenumber)}")
        print(f"  波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm$^{{-1}}$")
        print(f"  反射率范围: {reflectance.min():.3f} - {reflectance.max():.3f}")
        
        # 增强峰值检测
        peak_info = self.enhanced_peak_detection(wavenumber, reflectance)
        
        # 精确厚度计算
        thickness_result = self.calculate_precise_thickness(wavenumber, reflectance, peak_info)
        
        if thickness_result is not None:
            # 保存结果
            self.results[sample_name] = {
                'thickness_result': thickness_result,
                'peak_info': peak_info,
                'data': (wavenumber, reflectance)
            }
            
            # 生成可视化图表
            self.plot_precise_analysis(wavenumber, reflectance, peak_info, 
                                     thickness_result, sample_name)
        else:
            print(f"样品 {sample_name} 厚度计算失败")
    
    def plot_precise_analysis(self, wavenumber, reflectance, peak_info, 
                            thickness_result, sample_name):
        """
        绘制精确分析结果图表
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'{sample_name} - 碳化硅多光束干涉精确修正分析', fontsize=14, fontweight='bold')
        
        # 1. 光谱数据、峰值检测和模型拟合
        ax1.plot(wavenumber, reflectance, 'b-', linewidth=1, alpha=0.7, label='实验数据')
        
        if peak_info is not None:
            if 'smoothed_data' in peak_info:
                ax1.plot(wavenumber, peak_info['smoothed_data'], 'g-', linewidth=1.5, label='平滑数据')
            
            if len(peak_info['peak_wavenumbers']) > 0:
                start_idx, end_idx = peak_info['effective_range']
                peak_indices_global = peak_info['peaks'] + start_idx
                
                ax1.plot(wavenumber[peak_indices_global], reflectance[peak_indices_global], 
                        'ro', markersize=8, label=f'检测峰值 ({len(peak_info["peaks"])}个)')
        
        # 如果有拟合结果，显示拟合曲线
        if thickness_result['fit_result'] is not None:
            fitted_reflectance = thickness_result['fit_result']['fitted_reflectance']
            ax1.plot(wavenumber, fitted_reflectance, 'r--', linewidth=2, 
                    label=f'Fabry-Perot拟合 (R²={thickness_result["fit_quality"]:.3f})')
        
        ax1.set_xlabel('波数 (cm$^{-1}$)')
        ax1.set_ylabel('反射率')
        ax1.set_title('光谱数据与Fabry-Perot模型拟合')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 厚度计算结果对比
        thickness_labels = ['初步估计\n(峰间距法)', '精确结果\n(F-P拟合)']
        thickness_values = [thickness_result['initial_thickness'], thickness_result['final_thickness']]
        colors = ['lightblue', 'lightgreen']
        
        bars = ax2.bar(thickness_labels, thickness_values, color=colors, alpha=0.8)
        ax2.set_ylabel('厚度 (μm)')
        ax2.set_title('厚度计算方法对比')
        
        # 添加数值标签
        for bar, val in zip(bars, thickness_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 显示修正信息
        correction_text = f"修正幅度: {thickness_result['correction_amount']:.3f} μm\n" + \
                         f"修正比例: {thickness_result['correction_percent']:.2f}%\n" + \
                         f"不确定度: ±{thickness_result['thickness_uncertainty']:.3f} μm"
        
        ax2.text(0.5, max(thickness_values) * 0.7, correction_text, 
                ha='center', va='center', 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        # 3. 峰间距分析
        if peak_info is not None and len(peak_info['peak_wavenumbers']) > 1:
            intervals = np.diff(peak_info['peak_wavenumbers'])
            
            ax3.plot(range(1, len(intervals)+1), intervals, 'bo-', markersize=8, linewidth=2)
            ax3.axhline(y=thickness_result['peak_analysis']['avg_interval'], 
                       color='r', linestyle='--', linewidth=2, 
                       label=f'平均值: {thickness_result["peak_analysis"]["avg_interval"]:.2f}')
            
            # 显示标准差范围
            avg_val = thickness_result['peak_analysis']['avg_interval']
            std_val = thickness_result['peak_analysis']['std_interval']
            ax3.fill_between(range(1, len(intervals)+1), 
                           avg_val - std_val, avg_val + std_val, 
                           alpha=0.2, color='red', label=f'±1σ: {std_val:.2f}')
            
            ax3.set_xlabel('峰间距序号')
            ax3.set_ylabel('峰间距 (cm$^{-1}$)')
            ax3.set_title('峰间距一致性分析')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, '峰值数量不足', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('峰间距分析')
        
        # 4. 详细参数信息
        ax4.axis('off')
        
        # 创建详细信息文本
        info_text = f"""精确分析结果:

材料参数:
• 碳化硅折射率: {self.n_sic}
• 空气-SiC反射率: {self.R_air_sic:.4f}
• SiC-衬底反射率: {self.R_sic_sub:.4f}

峰值检测:
• 检测峰值数: {len(peak_info['peaks']) if peak_info else 0}
• 有效峰间距: {thickness_result['peak_analysis']['num_peaks']}
• 平均峰间距: {thickness_result['peak_analysis']['avg_interval']:.4f} cm⁻¹
• 峰间距标准差: {thickness_result['peak_analysis']['std_interval']:.4f} cm⁻¹

厚度计算:
• 初步估计: {thickness_result['initial_thickness']:.3f} μm
• 精确结果: {thickness_result['final_thickness']:.3f} ± {thickness_result['thickness_uncertainty']:.3f} μm
• 修正幅度: {thickness_result['correction_amount']:.3f} μm ({thickness_result['correction_percent']:.2f}%)

拟合质量:
• R²值: {thickness_result['fit_quality']:.4f}"""
        
        if thickness_result['fit_result'] is not None:
            info_text += f"\n• RMSE: {thickness_result['fit_result']['rmse']:.4f}"
            info_text += f"\n• 拟合R2: {thickness_result['fit_result']['fitted_R2']:.4f}"
        
        ax4.text(0.05, 0.95, info_text, transform=ax4.transAxes, fontsize=9,
                verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
        
        plt.tight_layout()
        
        # 保存图片
        filename = f"{sample_name}_precise_multibeam_analysis.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n精确分析图表已保存: {filename}")
        
        plt.show()
    
    def generate_final_report(self):
        """
        生成最终精确分析报告
        """
        print(f"\n{'='*100}")
        print("碳化硅多光束干涉精确修正分析 - 最终报告")
        print(f"{'='*100}")
        
        if not self.results:
            print("没有分析结果")
            return
        
        print(f"\n--- 精确厚度计算结果汇总 ---")
        
        for sample_name, result in self.results.items():
            thickness_result = result['thickness_result']
            
            print(f"\n{sample_name}:")
            print(f"  初步厚度（峰间距法）: {thickness_result['initial_thickness']:.3f} μm")
            print(f"  精确厚度（F-P拟合）: {thickness_result['final_thickness']:.3f} ± {thickness_result['thickness_uncertainty']:.3f} μm")
            print(f"  修正幅度: {thickness_result['correction_amount']:.3f} μm ({thickness_result['correction_percent']:.2f}%)")
            print(f"  拟合质量: R² = {thickness_result['fit_quality']:.4f}")
            
            if thickness_result['fit_result'] is not None:
                print(f"  拟合RMSE: {thickness_result['fit_result']['rmse']:.4f}")
                print(f"  拟合界面反射率: {thickness_result['fit_result']['fitted_R2']:.4f}")
        
        print(f"\n--- 多光束干涉修正效果评估 ---")
        
        total_samples = len(self.results)
        significant_corrections = 0
        total_correction = 0
        
        for sample_name, result in self.results.items():
            correction_percent = result['thickness_result']['correction_percent']
            total_correction += correction_percent
            
            if correction_percent > 1.0:  # 修正幅度 > 1%
                significant_corrections += 1
        
        avg_correction = total_correction / total_samples if total_samples > 0 else 0
        
        print(f"总样品数: {total_samples}")
        print(f"显著修正样品数: {significant_corrections} (修正幅度 > 1%)")
        print(f"平均修正幅度: {avg_correction:.2f}%")
        
        print(f"\n--- 精确修正算法优势 ---")
        print("1. 基于完整Fabry-Perot理论的精确建模")
        print("2. 同时拟合厚度和界面反射率参数")
        print("3. 提供拟合质量评估（R²、RMSE）")
        print("4. 增强的峰值检测算法减少误检")
        print("5. 多方法结合提高结果可靠性")
        
        print(f"\n--- 最终建议 ---")
        if significant_corrections > 0:
            print("对于碳化硅样品的多光束干涉修正:")
            print("1. 推荐使用Fabry-Perot拟合的精确厚度值")
            print("2. 考虑拟合不确定度进行误差分析")
            print("3. 验证拟合质量（R² > 0.95为优秀）")
            print("4. 关注界面反射率的物理合理性")
        else:
            print("对于当前碳化硅样品:")
            print("1. 多光束干涉修正效果有限")
            print("2. 峰间距方法已能提供足够精度")
            print("3. 重点关注峰值检测的准确性")
        
        print(f"\n--- 消除多光束干涉影响后的最终厚度结果 ---")
        for sample_name, result in self.results.items():
            thickness_result = result['thickness_result']
            print(f"{sample_name}: {thickness_result['final_thickness']:.3f} ± {thickness_result['thickness_uncertainty']:.3f} μm")

def main():
    """
    主分析函数
    """
    corrector = SiCPreciseMultiBeamCorrector()
    
    # 数据文件路径 - 使用预处理后的数据
    data_dir = "../02_数据预处理/预处理结果"
    
    samples = [
        ("附件1_savgol_preprocessed.xlsx", "附件1_碳化硅晶圆片"),
        ("附件2_savgol_preprocessed.xlsx", "附件2_碳化硅晶圆片")
    ]
    
    # 分析每个样品
    for filename, sample_name in samples:
        filepath = os.path.join(data_dir, filename)
        print(f"\n尝试分析: {sample_name}")
        print(f"文件路径: {filepath}")
        if os.path.exists(filepath):
            print(f"文件存在，开始分析...")
            corrector.analyze_sample(filepath, sample_name)
        else:
            print(f"错误：文件不存在: {filepath}")
    
    # 生成最终报告
    corrector.generate_final_report()
    
    return corrector

if __name__ == "__main__":
    corrector = main()