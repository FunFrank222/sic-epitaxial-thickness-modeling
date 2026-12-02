#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进峰值检测的多光束干涉分析

解决问题：
1. 避免后半段平坦区域被误识别为峰值
2. 提高峰值检测的准确性
3. 改进厚度计算的精度

必要条件推导：
(1) 高反射率条件：R1 = ((n1-n0)/(n1+n0))² > 0.15
(2) 精细度条件：F = 4R1/(1-R1)² > 10
(3) 对比度条件：V = (Imax-Imin)/(Imax+Imin) > 0.4
(4) 相干长度条件：lc = λ²/(2π∆λ) > 10d
(5) 峰锐度条件：Q = λ/∆λ > 20

作者：AI助手
日期：2025年
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.ndimage import gaussian_filter1d
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和编码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

class ImprovedPeakDetectionAnalyzer:
    """
    改进峰值检测的多光束干涉分析器
    """
    
    def __init__(self):
        self.results = {}
        self.c = 2.998e8  # 光速
        
    def load_excel_data(self, filepath):
        """
        加载Excel格式的光谱数据
        """
        try:
            df = pd.read_excel(filepath)
            print(f"Excel文件形状: {df.shape}")
            print(f"列名: {list(df.columns)}")
            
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
                
                print(f"有效数据点: {len(wavenumber)}")
                print(f"波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm$^{{-1}}$")
                print(f"反射率范围: {reflectance.min():.3f} - {reflectance.max():.3f}")
                
                return wavenumber, reflectance
            else:
                print("数据列数不足")
                return None, None
                
        except Exception as e:
            print(f"读取Excel文件失败: {e}")
            return None, None
    
    def improved_peak_detection(self, wavenumber, reflectance):
        """
        改进的峰值检测算法
        """
        print("\n=== 改进峰值检测分析 ===")
        
        # 1. 数据预处理 - 轻微平滑以减少噪声
        smoothed = savgol_filter(reflectance, window_length=5, polyorder=2)
        
        # 2. 计算一阶和二阶导数
        first_derivative = np.gradient(smoothed)
        second_derivative = np.gradient(first_derivative)
        
        # 3. 动态阈值计算
        reflectance_std = np.std(reflectance)
        reflectance_mean = np.mean(reflectance)
        
        # 基于数据特征的动态高度阈值
        height_threshold = reflectance_mean + 0.5 * reflectance_std
        
        # 4. 分段分析 - 避免后半段平坦区域的干扰
        # 找到反射率显著下降的分界点
        window_size = len(reflectance) // 10
        moving_avg = np.convolve(reflectance, np.ones(window_size)/window_size, mode='valid')
        
        # 寻找反射率急剧下降的位置
        decline_threshold = 0.1  # 10%的下降
        decline_points = []
        
        for i in range(len(moving_avg) - 1):
            if (moving_avg[i] - moving_avg[i+1]) / moving_avg[i] > decline_threshold:
                decline_points.append(i + window_size//2)
        
        # 确定有效分析区域
        if decline_points:
            effective_end = min(decline_points[0], int(0.7 * len(wavenumber)))
        else:
            effective_end = int(0.7 * len(wavenumber))  # 默认只分析前70%
        
        print(f"有效分析区域: 0 - {effective_end} (波数: {wavenumber[0]:.1f} - {wavenumber[effective_end]:.1f} cm$^{{-1}}$)")
        
        # 5. 在有效区域内进行峰值检测
        effective_wavenumber = wavenumber[:effective_end]
        effective_reflectance = smoothed[:effective_end]
        effective_second_deriv = second_derivative[:effective_end]
        
        # 峰值检测参数
        min_distance = max(10, len(effective_reflectance) // 50)  # 动态最小距离
        
        # 多重条件峰值检测
        peaks, properties = find_peaks(
            effective_reflectance,
            height=height_threshold,
            distance=min_distance,
            prominence=0.02,  # 峰的突出度
            width=3  # 最小峰宽
        )
        
        # 6. 进一步筛选峰值 - 基于二阶导数
        valid_peaks = []
        for peak in peaks:
            # 检查峰值处的二阶导数（应该为负）
            if peak < len(effective_second_deriv) and effective_second_deriv[peak] < -0.001:
                # 检查峰值的局部环境
                left_idx = max(0, peak - 5)
                right_idx = min(len(effective_reflectance), peak + 5)
                local_max = np.max(effective_reflectance[left_idx:right_idx])
                
                # 确保这确实是局部最大值
                if effective_reflectance[peak] >= 0.95 * local_max:
                    valid_peaks.append(peak)
        
        valid_peaks = np.array(valid_peaks)
        
        print(f"初始检测峰值: {len(peaks)} 个")
        print(f"筛选后有效峰值: {len(valid_peaks)} 个")
        
        # 7. 峰值质量评估
        peak_qualities = []
        if len(valid_peaks) > 0:
            for peak in valid_peaks:
                # 计算峰值质量分数
                height_score = effective_reflectance[peak] / np.max(effective_reflectance)
                
                # 计算峰的尖锐度
                if peak > 2 and peak < len(effective_reflectance) - 2:
                    sharpness = effective_reflectance[peak] - np.mean([
                        effective_reflectance[peak-2], effective_reflectance[peak+2]
                    ])
                    sharpness_score = min(1.0, sharpness / 0.1)
                else:
                    sharpness_score = 0.5
                
                # 综合质量分数
                quality = 0.6 * height_score + 0.4 * sharpness_score
                peak_qualities.append(quality)
        
        peak_info = {
            'peaks': valid_peaks,
            'peak_wavenumbers': effective_wavenumber[valid_peaks] if len(valid_peaks) > 0 else np.array([]),
            'peak_reflectances': effective_reflectance[valid_peaks] if len(valid_peaks) > 0 else np.array([]),
            'peak_qualities': np.array(peak_qualities),
            'effective_end': effective_end,
            'height_threshold': height_threshold,
            'smoothed_data': smoothed
        }
        
        return peak_info
    
    def calculate_improved_thickness(self, wavenumber, peak_info):
        """
        基于改进峰值检测的厚度计算
        """
        peaks = peak_info['peaks']
        peak_wavenumbers = peak_info['peak_wavenumbers']
        
        if len(peaks) < 2:
            print("峰值数量不足，使用默认厚度")
            return 5.0, 0.0
        
        # 计算峰间距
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
            return 5.0, 0.0
        
        avg_interval = np.mean(valid_intervals)
        std_interval = np.std(valid_intervals) if len(valid_intervals) > 1 else 0
        
        # 厚度计算
        n1 = 3.5  # 硅的折射率
        thickness = 1 / (2 * n1 * avg_interval) * 10000  # 转换为μm
        
        # 厚度不确定度
        thickness_uncertainty = thickness * (std_interval / avg_interval) if avg_interval > 0 else 0
        
        print(f"\n厚度计算结果:")
        print(f"  有效峰间距: {len(valid_intervals)} 个")
        print(f"  平均峰间距: {avg_interval:.4f} cm$^{{-1}}$")
        print(f"  峰间距标准差: {std_interval:.4f} cm$^{{-1}}$")
        print(f"  计算厚度: {thickness:.2f} ± {thickness_uncertainty:.2f} μm")
        
        return thickness, thickness_uncertainty
    
    def check_condition_1_high_reflectance(self, n1=3.5, n0=1.0):
        """
        条件1：高反射率条件 R1 = ((n1-n0)/(n1+n0))² > 0.15
        """
        R1 = ((n1 - n0) / (n1 + n0))**2
        condition_met = R1 > 0.15
        
        result = {
            'R1': R1,
            '阈值': 0.15,
            '满足条件': condition_met,
            '描述': f'空气-硅界面反射率 R1 = {R1:.4f}'
        }
        
        print(f"条件1 - 高反射率条件:")
        print(f"  R1 = ((n1-n0)/(n1+n0))² = {R1:.4f}")
        print(f"  阈值: > 0.15")
        print(f"  结果: {'满足' if condition_met else '不满足'}")
        
        return result
    
    def check_condition_2_finesse(self, R1):
        """
        条件2：精细度条件 F = 4R1/(1-R1)² > 10
        """
        if R1 >= 1:
            F = float('inf')
        else:
            F = 4 * R1 / (1 - R1)**2
        
        condition_met = F > 10
        
        result = {
            'F': F,
            '阈值': 10,
            '满足条件': condition_met,
            '描述': f'精细度 F = {F:.2f}'
        }
        
        print(f"\n条件2 - 精细度条件:")
        print(f"  F = 4R1/(1-R1)² = {F:.2f}")
        print(f"  阈值: > 10")
        print(f"  结果: {'满足' if condition_met else '不满足'}")
        
        return result
    
    def check_condition_3_contrast(self, reflectance, effective_end):
        """
        条件3：对比度条件 V = (Imax-Imin)/(Imax+Imin) > 0.4
        只在有效区域内计算
        """
        effective_reflectance = reflectance[:effective_end]
        
        Imax = np.max(effective_reflectance)
        Imin = np.min(effective_reflectance)
        
        if (Imax + Imin) == 0:
            V = 0
        else:
            V = (Imax - Imin) / (Imax + Imin)
        
        condition_met = V > 0.4
        
        result = {
            'V': V,
            'Imax': Imax,
            'Imin': Imin,
            '阈值': 0.4,
            '满足条件': condition_met,
            '描述': f'对比度 V = {V:.3f}'
        }
        
        print(f"\n条件3 - 对比度条件:")
        print(f"  有效区域 Imax = {Imax:.3f}, Imin = {Imin:.3f}")
        print(f"  V = (Imax-Imin)/(Imax+Imin) = {V:.3f}")
        print(f"  阈值: > 0.4")
        print(f"  结果: {'满足' if condition_met else '不满足'}")
        
        return result
    
    def check_condition_4_coherence(self, wavenumber, thickness, thickness_uncertainty):
        """
        条件4：相干长度条件 lc = λ²/(2π∆λ) > 10d
        """
        # 估计光谱分辨率
        delta_wavenumber = np.mean(np.diff(wavenumber))  # cm⁻¹
        
        # 计算相干长度
        center_wavenumber = np.mean(wavenumber)
        center_wavelength_cm = 1 / center_wavenumber  # cm
        center_wavelength_um = center_wavelength_cm * 10000  # μm
        
        # 相干长度 lc = λ²/(2π∆λ)
        delta_lambda_um = (1/center_wavenumber - 1/(center_wavenumber + delta_wavenumber)) * 10000
        if delta_lambda_um > 0:
            lc = center_wavelength_um**2 / (2 * np.pi * delta_lambda_um)
        else:
            lc = 1000  # 默认大值
        
        condition_met = lc > 10 * thickness
        
        result = {
            'thickness': thickness,
            'thickness_uncertainty': thickness_uncertainty,
            'lc': lc,
            'center_wavelength_um': center_wavelength_um,
            'delta_lambda_um': delta_lambda_um,
            '阈值': 10 * thickness,
            '满足条件': condition_met,
            '描述': f'相干长度 lc = {lc:.1f} μm, 10d = {10*thickness:.1f} μm'
        }
        
        print(f"\n条件4 - 相干长度条件:")
        print(f"  改进厚度: d = {thickness:.2f} ± {thickness_uncertainty:.2f} μm")
        print(f"  中心波长: λ = {center_wavelength_um:.2f} μm")
        print(f"  光谱分辨率: ∆λ = {delta_lambda_um:.4f} μm")
        print(f"  相干长度: lc = λ²/(2π∆λ) = {lc:.1f} μm")
        print(f"  阈值: lc > 10d = {10*thickness:.1f} μm")
        print(f"  结果: {'满足' if condition_met else '不满足'}")
        
        return result
    
    def check_condition_5_peak_sharpness(self, wavenumber, peak_info):
        """
        条件5：峰锐度条件 Q = λ/∆λ > 20
        基于改进的峰值检测结果
        """
        peaks = peak_info['peaks']
        peak_wavenumbers = peak_info['peak_wavenumbers']
        reflectance = peak_info['peak_reflectances']
        
        if len(peaks) == 0:
            Q = 0
            condition_met = False
        else:
            # 使用改进的峰宽计算
            try:
                # 只在有效区域内计算峰宽
                effective_end = peak_info['effective_end']
                effective_reflectance = peak_info['smoothed_data'][:effective_end]
                
                widths, width_heights, left_ips, right_ips = peak_widths(
                    effective_reflectance, peaks, rel_height=0.5
                )
                
                # 转换为波数单位的宽度
                avg_width_points = np.mean(widths)
                delta_wavenumber_avg = np.mean(np.diff(wavenumber))
                avg_width_wavenumber = avg_width_points * delta_wavenumber_avg
                
                # 计算中心波数对应的波长
                center_wavenumber = np.mean(peak_wavenumbers)
                center_wavelength_cm = 1 / center_wavenumber
                
                # 计算Q值：Q = λ/∆λ
                delta_lambda = center_wavelength_cm**2 * avg_width_wavenumber
                Q = center_wavelength_cm / delta_lambda if delta_lambda > 0 else 0
                
            except:
                Q = 0
        
        condition_met = Q > 20
        
        result = {
            'Q': Q,
            'peak_count': len(peaks),
            '阈值': 20,
            '满足条件': condition_met,
            '描述': f'峰锐度 Q = {Q:.1f}'
        }
        
        print(f"\n条件5 - 峰锐度条件:")
        print(f"  有效峰值数量: {len(peaks)}")
        if len(peaks) > 0:
            print(f"  峰锐度: Q = λ/∆λ = {Q:.1f}")
        print(f"  阈值: > 20")
        print(f"  结果: {'满足' if condition_met else '不满足'}")
        
        return result
    
    def comprehensive_analysis(self, wavenumber, reflectance, sample_name):
        """
        综合分析所有5个条件（改进版）
        """
        print(f"\n{'='*80}")
        print(f"样品 {sample_name} 改进多光束干涉条件分析")
        print(f"{'='*80}")
        
        # 改进的峰值检测
        peak_info = self.improved_peak_detection(wavenumber, reflectance)
        
        # 改进的厚度计算
        thickness, thickness_uncertainty = self.calculate_improved_thickness(wavenumber, peak_info)
        
        # 条件1：高反射率
        cond1 = self.check_condition_1_high_reflectance()
        
        # 条件2：精细度
        cond2 = self.check_condition_2_finesse(cond1['R1'])
        
        # 条件3：对比度（基于有效区域）
        cond3 = self.check_condition_3_contrast(reflectance, peak_info['effective_end'])
        
        # 条件4：相干长度（使用改进厚度）
        cond4 = self.check_condition_4_coherence(wavenumber, thickness, thickness_uncertainty)
        
        # 条件5：峰锐度（基于改进峰值检测）
        cond5 = self.check_condition_5_peak_sharpness(wavenumber, peak_info)
        
        # 综合评估
        conditions = [cond1, cond2, cond3, cond4, cond5]
        satisfied_count = sum(1 for cond in conditions if cond['满足条件'])
        total_count = len(conditions)
        
        print(f"\n{'='*60}")
        print(f"改进分析综合评估结果")
        print(f"{'='*60}")
        print(f"满足条件数: {satisfied_count}/{total_count}")
        print(f"满足比例: {satisfied_count/total_count:.2f}")
        
        # 判断标准：至少满足4个条件才认为存在多光束干涉
        multi_beam_exists = satisfied_count >= 4
        
        print(f"\n最终结论: {'存在多光束干涉' if multi_beam_exists else '不存在显著多光束干涉'}")
        
        if multi_beam_exists:
            print(f"\n多光束干涉特征（改进分析）:")
            print(f"  - 厚度估计: {thickness:.2f} ± {thickness_uncertainty:.2f} μm")
            print(f"  - 有效峰值数: {len(peak_info['peaks'])} 个")
            print(f"  - 界面反射率: {cond1['R1']:.4f}")
            print(f"  - 精细度: {cond2['F']:.2f}")
            print(f"  - 有效区域对比度: {cond3['V']:.3f}")
        
        analysis_result = {
            '样品名称': sample_name,
            '条件1_高反射率': cond1,
            '条件2_精细度': cond2,
            '条件3_对比度': cond3,
            '条件4_相干长度': cond4,
            '条件5_峰锐度': cond5,
            '满足条件数': satisfied_count,
            '总条件数': total_count,
            '满足比例': satisfied_count/total_count,
            '多光束干涉': multi_beam_exists,
            '厚度估计': thickness,
            '厚度不确定度': thickness_uncertainty,
            '峰值信息': peak_info
        }
        
        return analysis_result
    
    def plot_improved_analysis_results(self, wavenumber, reflectance, analysis_result, sample_name):
        """
        绘制改进分析结果
        """
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        fig.suptitle(f'{sample_name} 改进峰值检测的多光束干涉分析', fontsize=16)
        
        peak_info = analysis_result['峰值信息']
        peaks = peak_info['peaks']
        effective_end = peak_info['effective_end']
        smoothed_data = peak_info['smoothed_data']
        
        # 1. 原始光谱 vs 平滑光谱
        ax1 = axes[0, 0]
        ax1.plot(wavenumber, reflectance, 'b-', alpha=0.5, linewidth=1, label='原始数据')
        ax1.plot(wavenumber, smoothed_data, 'r-', linewidth=1.5, label='平滑数据')
        ax1.axvline(wavenumber[effective_end], color='green', linestyle='--', alpha=0.7, label='有效区域边界')
        ax1.set_xlabel('波数 (cm$^{-1}$)')
        ax1.set_ylabel('反射率')
        ax1.set_title('数据预处理对比')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 改进的峰值检测
        ax2 = axes[0, 1]
        ax2.plot(wavenumber[:effective_end], smoothed_data[:effective_end], 'b-', alpha=0.7, linewidth=1.5)
        if len(peaks) > 0:
            peak_wavenumbers = wavenumber[peaks]
            peak_reflectances = smoothed_data[peaks]
            ax2.plot(peak_wavenumbers, peak_reflectances, 'ro', markersize=6, 
                    label=f'有效峰值 ({len(peaks)}个)')
            ax2.legend()
        ax2.axhline(peak_info['height_threshold'], color='orange', linestyle=':', alpha=0.7, label='高度阈值')
        ax2.set_xlabel('波数 (cm$^{-1}$)')
        ax2.set_ylabel('反射率')
        ax2.set_title('改进峰值检测（有效区域）')
        ax2.grid(True, alpha=0.3)
        
        # 3. 峰值质量分析
        ax3 = axes[0, 2]
        if len(peaks) > 0 and len(peak_info['peak_qualities']) > 0:
            bars = ax3.bar(range(len(peaks)), peak_info['peak_qualities'], 
                          color='skyblue', alpha=0.7)
            ax3.axhline(0.7, color='red', linestyle='--', alpha=0.7, label='质量阈值')
            ax3.set_xlabel('峰值序号')
            ax3.set_ylabel('质量分数')
            ax3.set_title('峰值质量评估')
            ax3.legend()
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)
        else:
            ax3.text(0.5, 0.5, '无有效峰值', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('峰值质量评估')
        ax3.grid(True, alpha=0.3)
        
        # 4. 条件满足情况
        ax4 = axes[1, 0]
        condition_names = ['高反射率', '精细度', '对比度', '相干长度', '峰锐度']
        satisfied = [
            analysis_result['条件1_高反射率']['满足条件'],
            analysis_result['条件2_精细度']['满足条件'],
            analysis_result['条件3_对比度']['满足条件'],
            analysis_result['条件4_相干长度']['满足条件'],
            analysis_result['条件5_峰锐度']['满足条件']
        ]
        
        colors = ['green' if s else 'red' for s in satisfied]
        bars = ax4.bar(range(len(condition_names)), [1 if s else 0 for s in satisfied], 
                      color=colors, alpha=0.7)
        ax4.set_xticks(range(len(condition_names)))
        ax4.set_xticklabels(condition_names, rotation=45, ha='right')
        ax4.set_ylabel('满足情况')
        ax4.set_title('多光束干涉条件（改进版）')
        ax4.set_ylim(0, 1.2)
        
        # 添加数值标签
        for i, (bar, satisfied_val) in enumerate(zip(bars, satisfied)):
            height = bar.get_height()
            symbol = 'YES' if satisfied_val else 'NO'
            color = 'green' if satisfied_val else 'red'
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    symbol, ha='center', va='bottom', fontsize=10, 
                    fontweight='bold', color=color)
        
        # 5. 厚度计算对比
        ax5 = axes[1, 1]
        ax5.axis('off')
        
        thickness_text = "厚度计算结果\n\n"
        thickness_text += f"改进算法厚度:\n"
        thickness_text += f"{analysis_result['厚度估计']:.2f} +/- {analysis_result['厚度不确定度']:.2f} um\n\n"
        thickness_text += f"有效峰值数: {len(peaks)}\n"
        thickness_text += f"分析区域: 前{effective_end}个点\n"
        thickness_text += f"({wavenumber[0]:.0f} - {wavenumber[effective_end]:.0f} cm$^{{-1}}$)\n\n"
        thickness_text += "改进点:\n"
        thickness_text += "- 避免后段平坦区域\n"
        thickness_text += "- 峰值质量筛选\n"
        thickness_text += "- 不确定度评估"
        
        ax5.text(0.1, 0.9, thickness_text, transform=ax5.transAxes, 
                fontsize=11, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 6. 参数数值对比
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        param_text = "条件参数值\n\n"
        param_text += f"R1 = {analysis_result['条件1_高反射率']['R1']:.4f} (>0.15)\n"
        param_text += f"F = {analysis_result['条件2_精细度']['F']:.2f} (>10)\n"
        param_text += f"V = {analysis_result['条件3_对比度']['V']:.3f} (>0.4)\n"
        param_text += f"lc = {analysis_result['条件4_相干长度']['lc']:.1f} um\n"
        param_text += f"10d = {analysis_result['条件4_相干长度']['阈值']:.1f} um\n"
        param_text += f"Q = {analysis_result['条件5_峰锐度']['Q']:.1f} (>20)\n\n"
        param_text += "注：基于改进算法计算"
        
        ax6.text(0.1, 0.9, param_text, transform=ax6.transAxes, 
                fontsize=11, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # 7. 结论总结
        ax7 = axes[2, 0]
        ax7.axis('off')
        
        conclusion_text = "改进分析结论\n\n"
        conclusion_text += f"满足条件: {analysis_result['满足条件数']}/{analysis_result['总条件数']}\n"
        conclusion_text += f"满足比例: {analysis_result['满足比例']:.2f}\n\n"
        
        if analysis_result['多光束干涉']:
            conclusion_text += "结论: 存在多光束干涉\n"
            conclusion_text += "建议使用多光束模型\n\n"
            conclusion_text += "改进效果:\n"
            conclusion_text += "- 更准确的峰值检测\n"
            conclusion_text += "- 更可靠的厚度计算\n"
            conclusion_text += "- 避免后段噪声干扰"
        else:
            conclusion_text += "结论: 不存在显著多光束干涉\n"
            conclusion_text += "建议使用双光束模型"
        
        color = 'lightgreen' if analysis_result['多光束干涉'] else 'lightcoral'
        ax7.text(0.1, 0.9, conclusion_text, transform=ax7.transAxes, 
                fontsize=11, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
        
        # 8. 峰间距分析
        ax8 = axes[2, 1]
        if len(peaks) > 1:
            peak_wavenumbers = wavenumber[peaks]
            intervals = np.diff(peak_wavenumbers)
            
            ax8.plot(range(len(intervals)), intervals, 'bo-', markersize=4, linewidth=1.5)
            ax8.axhline(np.mean(intervals), color='red', linestyle='--', alpha=0.7, 
                       label=f'平均值: {np.mean(intervals):.3f}')
            ax8.set_xlabel('峰间距序号')
            ax8.set_ylabel('峰间距 (cm$^{-1}$)')
            ax8.set_title('峰间距一致性分析')
            ax8.legend()
            ax8.grid(True, alpha=0.3)
        else:
            ax8.text(0.5, 0.5, '峰值数量不足\n无法分析峰间距', 
                    ha='center', va='center', transform=ax8.transAxes)
            ax8.set_title('峰间距一致性分析')
        
        # 9. 算法改进说明
        ax9 = axes[2, 2]
        ax9.axis('off')
        
        improvement_text = "算法改进说明\n\n"
        improvement_text += "1. 动态区域划分\n"
        improvement_text += "   • 自动识别有效分析区域\n"
        improvement_text += "   • 避免后段平坦区域干扰\n\n"
        improvement_text += "2. 多重峰值筛选\n"
        improvement_text += "   • 高度阈值筛选\n"
        improvement_text += "   • 二阶导数验证\n"
        improvement_text += "   • 质量分数评估\n\n"
        improvement_text += "3. 不确定度评估\n"
        improvement_text += "   • 峰间距标准差\n"
        improvement_text += "   • 厚度计算误差"
        
        ax9.text(0.1, 0.9, improvement_text, transform=ax9.transAxes, 
                fontsize=10, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
        
        plt.tight_layout()
        
        # 保存图片
        output_path = f'{sample_name}_改进峰值检测多光束分析.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n改进分析图表已保存: {output_path}")
        
        plt.show()
    
    def analyze_sample(self, filepath, sample_name):
        """
        分析单个样品（改进版）
        """
        print(f"\n{'='*100}")
        print(f"开始改进分析样品: {sample_name}")
        print(f"文件路径: {filepath}")
        print(f"{'='*100}")
        
        # 加载数据
        wavenumber, reflectance = self.load_excel_data(filepath)
        
        if wavenumber is None or reflectance is None:
            print(f"无法加载 {sample_name} 的数据")
            return None
        
        # 综合分析
        analysis_result = self.comprehensive_analysis(wavenumber, reflectance, sample_name)
        
        # 绘制结果
        self.plot_improved_analysis_results(wavenumber, reflectance, analysis_result, sample_name)
        
        # 保存结果
        self.results[sample_name] = analysis_result
        
        return analysis_result
    
    def generate_final_report(self):
        """
        生成最终分析报告（改进版）
        """
        print(f"\n{'='*120}")
        print("改进峰值检测的多光束干涉分析最终报告")
        print(f"{'='*120}")
        
        for sample_name, result in self.results.items():
            print(f"\n--- {sample_name} 改进分析结果 ---")
            
            print(f"厚度估计: {result['厚度估计']:.2f} ± {result['厚度不确定度']:.2f} μm")
            print(f"有效峰值数: {len(result['峰值信息']['peaks'])} 个")
            print(f"满足条件: {result['满足条件数']}/{result['总条件数']} ({result['满足比例']:.2f})")
            
            # 各条件详情
            conditions = ['条件1_高反射率', '条件2_精细度', '条件3_对比度', '条件4_相干长度', '条件5_峰锐度']
            for i, cond_key in enumerate(conditions, 1):
                cond = result[cond_key]
                status = 'YES' if cond['满足条件'] else 'NO'
            print(f"  条件{i}: {status} {cond['描述']}")
            
            conclusion = "存在多光束干涉" if result['多光束干涉'] else "不存在显著多光束干涉"
            print(f"  结论: {conclusion}")
        
        # 总体统计
        print(f"\n--- 改进算法总体结论 ---")
        total_samples = len(self.results)
        multi_beam_samples = sum(1 for result in self.results.values() if result['多光束干涉'])
        
        print(f"总样品数: {total_samples}")
        print(f"存在多光束干涉: {multi_beam_samples} 个")
        if total_samples > 0:
            print(f"多光束干涉比例: {multi_beam_samples/total_samples*100:.1f}%")
        
        print("\n改进算法优势:")
        print("1. 避免后段平坦区域的峰值误检")
        print("2. 提供厚度计算的不确定度评估")
        print("3. 多重峰值质量筛选机制")
        print("4. 动态阈值和区域划分")
        
        if multi_beam_samples > 0:
            print("\n建议:")
            print("1. 使用改进的多光束干涉模型进行精确厚度计算")
            print("2. 考虑厚度不确定度进行误差分析")
            print("3. 重点关注有效分析区域的数据质量")
        else:
            print("\n建议:")
            print("1. 检查数据质量和测量条件")
            print("2. 考虑使用双光束干涉模型")
            print("3. 评估样品表面质量和界面特性")

def main():
    """
    主分析函数（改进版）
    """
    analyzer = ImprovedPeakDetectionAnalyzer()
    
    # 数据文件路径
    data_dir = "../01_原始数据"
    
    samples = [
        ("附件3.xlsx", "附件3_硅晶圆片"),
        ("附件4.xlsx", "附件4_硅晶圆片")
    ]
    
    # 分析每个样品
    for filename, sample_name in samples:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            analyzer.analyze_sample(filepath, sample_name)
        else:
            print(f"文件不存在: {filepath}")
    
    # 生成最终报告
    analyzer.generate_final_report()
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()