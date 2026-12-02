#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
光谱数据Savitzky-Golay预处理算法

本程序实现基于Savitzky-Golay滤波器的光谱数据预处理方法，主要用于：
1. 光谱数据的平滑处理和噪声去除
2. 异常值检测与移除（基于IQR方法）
3. 高频噪声降低（低通滤波）
4. 信噪比评估与改善分析
5. 预处理效果的可视化分析

适用于红外光谱、拉曼光谱等各类光谱数据的预处理
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import iqr
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib中文字体和数学符号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

class SavitzkyGolayPreprocessor:
    """
    Savitzky-Golay光谱数据预处理器
    
    主要功能：
    1. IQR方法异常值检测和移除
    2. Savitzky-Golay平滑滤波
    3. 低通滤波降低高频噪声
    4. 信噪比评估和改善分析
    """
    
    def __init__(self, window_length=11, polyorder=3):
        """
        初始化预处理器
        
        参数:
        window_length: SG滤波器窗口长度（必须为奇数）
        polyorder: 多项式拟合阶数
        """
        self.window_length = window_length if window_length % 2 == 1 else window_length + 1
        self.polyorder = polyorder
        self.preprocessing_log = []
        
    def load_data(self, file_path):
        """
        加载光谱数据
        
        参数:
        file_path: Excel文件路径
        
        返回:
        dict: 包含波数和反射率的字典
        """
        try:
            df = pd.read_excel(file_path)
            # 第一列为波数，第二列为反射率
            wavenumber = df.iloc[:, 0].values
            reflectance = df.iloc[:, 1].values
            
            # 移除无效数据点
            valid_mask = ~(np.isnan(wavenumber) | np.isnan(reflectance))
            wavenumber = wavenumber[valid_mask]
            reflectance = reflectance[valid_mask]
            
            return {
                'wavenumber': wavenumber,
                'reflectance': reflectance
            }
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None
    
    def detect_outliers_iqr(self, data, factor=1.5):
        """
        使用IQR方法检测异常值
        
        IQR（四分位距）异常值检测原理：
        计算第一四分位数Q1和第三四分位数Q3
        IQR = Q3 - Q1
        异常值：小于Q1-factor*IQR或大于Q3+factor*IQR的值
        
        参数:
        data: 输入数据数组
        factor: IQR倍数因子，默认1.5
        
        返回:
        mask: 正常值的布尔掩码
        """
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        mask = (data >= lower_bound) & (data <= upper_bound)
        return mask
    
    def savitzky_golay_smooth(self, signal_data, window_length=None, polyorder=None):
        """
        应用Savitzky-Golay平滑滤波
        
        参数:
        signal_data: 输入信号
        window_length: 滤波器窗口长度（可选，默认使用类参数）
        polyorder: 多项式阶数（可选，默认使用类参数）
        
        返回:
        smoothed_signal: 平滑后的信号
        """
        if window_length is None:
            window_length = self.window_length
        if polyorder is None:
            polyorder = self.polyorder
            
        # 确保窗口长度不超过信号长度
        if window_length >= len(signal_data):
            window_length = len(signal_data) - 1
            if window_length % 2 == 0:
                window_length -= 1
            if window_length < 3:
                window_length = 3
        
        # 确保多项式阶数小于窗口长度
        if polyorder >= window_length:
            polyorder = window_length - 1
        
        try:
            smoothed_signal = signal.savgol_filter(signal_data, window_length, polyorder)
            return smoothed_signal
        except Exception as e:
            print(f"Savitzky-Golay平滑失败: {e}")
            return signal_data
    
    def reduce_high_frequency_noise(self, wavenumber, reflectance, cutoff_freq=0.1):
        """
        使用低通滤波降低高频噪声
        
        参数:
        wavenumber: 波数数组
        reflectance: 反射率数组
        cutoff_freq: 截止频率（归一化，0-1）
        
        返回:
        filtered_reflectance: 滤波后的反射率
        """
        try:
            # 设计Butterworth低通滤波器
            b, a = signal.butter(4, cutoff_freq, btype='low')
            
            # 应用零相位滤波
            filtered_reflectance = signal.filtfilt(b, a, reflectance)
            
            return filtered_reflectance
        except Exception as e:
            print(f"高频噪声降低失败: {e}")
            return reflectance
    
    def estimate_snr(self, signal):
        """
        使用保守方法估算信噪比
        
        参数:
        signal: 输入信号
        
        返回:
        snr: 信噪比估算值（保守估计）
        """
        # 使用保守的信噪比计算方法
        # SNR = 信号均值 / 噪声标准差
        
        signal_mean = np.mean(np.abs(signal))
        
        # 多种噪声估算方法组合，取较大值进行保守估计
        noise_estimates = []
        
        if len(signal) > 10:
            # 方法1: 使用一阶差分估算噪声
            first_diff = np.diff(signal)
            noise_est_1 = np.std(first_diff) / np.sqrt(2)  # 标准化
            noise_estimates.append(noise_est_1)
            
            # 方法2: 使用高频分量估算噪声
            if len(signal) > 20:
                # 使用信号的高频部分（后1/4）作为噪声估计
                high_freq_portion = signal[-len(signal)//4:]
                noise_est_2 = np.std(high_freq_portion) * 0.5  # 保守系数
                noise_estimates.append(noise_est_2)
            
            # 方法3: 使用移动标准差的最小值
            window_size = min(10, len(signal)//10)
            if window_size > 2:
                moving_stds = []
                for i in range(len(signal) - window_size + 1):
                    window_std = np.std(signal[i:i+window_size])
                    moving_stds.append(window_std)
                noise_est_3 = np.min(moving_stds) * 1.5  # 保守系数
                noise_estimates.append(noise_est_3)
        
        # 如果数据点不足，使用信号标准差的固定比例
        if not noise_estimates:
            noise_estimates.append(np.std(signal) * 0.3)  # 保守估计
        
        # 取噪声估算的最大值（最保守）
        noise_std = max(noise_estimates)
        
        # 确保噪声不为零
        if noise_std <= 0:
            noise_std = signal_mean * 0.01  # 1%的信号作为最小噪声
        
        # 计算信噪比（线性比值）
        if noise_std > 0:
            snr = signal_mean / noise_std
            # 限制最大信噪比，避免过度乐观
            snr = min(snr, 100)  # 最大100倍改善
        else:
            snr = 10  # 默认合理值
        
        return snr
    
    def comprehensive_preprocess(self, wavenumber, reflectance, dataset_name="Unknown"):
        """
        基于Savitzky-Golay方法的综合预处理流水线
        
        参数:
        wavenumber: 波数数组
        reflectance: 反射率数组
        dataset_name: 数据集名称
        
        返回:
        processed_data: 处理后的数据字典
        processing_report: 处理报告
        """
        print(f"\n开始Savitzky-Golay预处理: {dataset_name}")
        print("=" * 50)
        
        original_data = {
            'wavenumber': wavenumber.copy(),
            'reflectance': reflectance.copy()
        }
        
        processing_report = {
            'dataset_name': dataset_name,
            'original_points': len(wavenumber),
            'steps': []
        }
        
        # 步骤1: 基础数据质量评估
        print("步骤1: 基础数据质量评估")
        original_snr = self.estimate_snr(reflectance)
        print(f"  原始信噪比: {original_snr:.2f}")
        print(f"  数据点数: {len(wavenumber)}")
        print(f"  波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm^-1")
        print(f"  反射率范围: {reflectance.min():.3f} - {reflectance.max():.3f}")
        
        processing_report['steps'].append({
            'step': 'initial_assessment',
            'original_snr': original_snr,
            'original_points': len(wavenumber)
        })
        
        # 步骤2: 异常值检测与移除
        print("\n步骤2: 异常值检测与移除")
        outlier_mask = self.detect_outliers_iqr(reflectance)
        outliers_removed = np.sum(~outlier_mask)
        print(f"  检测到异常值: {outliers_removed} ({outliers_removed/len(reflectance)*100:.1f}%)")
        
        # 应用异常值过滤
        wavenumber_filtered = wavenumber[outlier_mask]
        reflectance_filtered = reflectance[outlier_mask]
        
        processing_report['steps'].append({
            'step': 'outlier_removal',
            'outliers_removed': outliers_removed,
            'remaining_points': len(wavenumber_filtered)
        })
        
        # 步骤3: Savitzky-Golay平滑
        print("\n步骤3: Savitzky-Golay平滑")
        print(f"  窗口长度: {self.window_length}")
        print(f"  多项式阶数: {self.polyorder}")
        
        reflectance_smoothed = self.savitzky_golay_smooth(reflectance_filtered)
        smoothed_snr = self.estimate_snr(reflectance_smoothed)
        print(f"  平滑后信噪比: {smoothed_snr:.2f}")
        print(f"  信噪比改善: {smoothed_snr/original_snr:.2f}x")
        
        processing_report['steps'].append({
            'step': 'savitzky_golay_smoothing',
            'window_length': self.window_length,
            'polyorder': self.polyorder,
            'smoothed_snr': smoothed_snr,
            'snr_improvement': smoothed_snr/original_snr
        })
        
        # 步骤4: 降低高频噪声
        print("\n步骤4: 降低高频噪声")
        reflectance_denoised = self.reduce_high_frequency_noise(wavenumber_filtered, reflectance_smoothed)
        final_snr = self.estimate_snr(reflectance_denoised)
        print(f"  最终信噪比: {final_snr:.2f}")
        print(f"  总体改善: {final_snr/original_snr:.2f}x")
        
        processing_report['steps'].append({
            'step': 'high_frequency_noise_reduction',
            'final_snr': final_snr,
            'total_improvement': final_snr/original_snr
        })
        
        # 最终结果
        processed_data = {
            'wavenumber': wavenumber_filtered,
            'reflectance': reflectance_denoised,
            'original_data': original_data,
            'intermediate_results': {
                'after_outlier_removal': {'wavenumber': wavenumber_filtered, 'reflectance': reflectance_filtered},
                'after_savgol_smoothing': {'wavenumber': wavenumber_filtered, 'reflectance': reflectance_smoothed}
            }
        }
        
        processing_report['final_points'] = len(wavenumber_filtered)
        processing_report['total_removed'] = len(wavenumber) - len(wavenumber_filtered)
        processing_report['final_snr'] = final_snr
        processing_report['total_improvement'] = final_snr/original_snr
        
        print(f"\nSavitzky-Golay预处理完成!")
        print(f"  原始数据点: {len(wavenumber)}")
        print(f"  最终数据点: {len(wavenumber_filtered)}")
        print(f"  移除数据点: {len(wavenumber) - len(wavenumber_filtered)} ({(len(wavenumber) - len(wavenumber_filtered))/len(wavenumber)*100:.1f}%)")
        
        return processed_data, processing_report
    
    def plot_analysis(self, processed_data, processing_report, save_path=None):
        """
        绘制综合分析图表
        
        参数:
        processed_data: 处理后的数据字典
        processing_report: 处理报告字典
        save_path: 图像保存路径
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Savitzky-Golay预处理分析结果 - {processing_report["dataset_name"]}', fontsize=16, fontweight='bold')
        
        original = processed_data['original_data']
        intermediate = processed_data['intermediate_results']
        final = processed_data
        
        # 图1: 原始数据与最终结果对比
        axes[0, 0].plot(original['wavenumber'], original['reflectance'], 'b-', alpha=0.7, label='原始数据', linewidth=1)
        axes[0, 0].plot(final['wavenumber'], final['reflectance'], 'r-', alpha=0.8, label='最终结果', linewidth=1.5)
        axes[0, 0].set_xlabel('波数 (cm$^{-1}$)')
        axes[0, 0].set_ylabel('反射率')
        axes[0, 0].set_title('原始数据 vs 最终结果')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 图2: 处理步骤对比
        axes[0, 1].plot(original['wavenumber'], original['reflectance'], 'b-', alpha=0.5, label='原始数据', linewidth=1)
        axes[0, 1].plot(intermediate['after_outlier_removal']['wavenumber'], intermediate['after_outlier_removal']['reflectance'], 
                       'g-', alpha=0.6, label='异常值移除后', linewidth=1)
        axes[0, 1].plot(intermediate['after_savgol_smoothing']['wavenumber'], intermediate['after_savgol_smoothing']['reflectance'], 
                       'orange', alpha=0.7, label='SG平滑后', linewidth=1)
        axes[0, 1].plot(final['wavenumber'], final['reflectance'], 'r-', alpha=0.8, label='最终结果', linewidth=1.5)
        axes[0, 1].set_xlabel('波数 (cm$^{-1}$)')
        axes[0, 1].set_ylabel('反射率')
        axes[0, 1].set_title('处理步骤对比')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 图3: 信噪比改善
        steps = ['原始', '异常值移除', 'SG平滑', '降噪']
        snr_values = []
        
        for step in processing_report['steps']:
            if 'original_snr' in step:
                snr_values.append(step['original_snr'])
            elif 'smoothed_snr' in step:
                snr_values.append(step['smoothed_snr'])
            elif 'final_snr' in step:
                snr_values.append(step['final_snr'])
        
        # Ensure length matches
        while len(snr_values) < len(steps):
            snr_values.append(snr_values[-1] if snr_values else 1)
        snr_values = snr_values[:len(steps)]
        
        axes[0, 2].bar(steps, snr_values, color=['blue', 'green', 'orange', 'red'])
        axes[0, 2].set_ylabel('信噪比')
        axes[0, 2].set_title('信噪比改善过程')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 图4: 残差分析
        if len(original['wavenumber']) == len(final['wavenumber']):
            residuals = original['reflectance'] - final['reflectance']
            residual_wavenumber = original['wavenumber']
        else:
            # Interpolate to same length for comparison
            from scipy.interpolate import interp1d
            f_interp = interp1d(final['wavenumber'], final['reflectance'], 
                               bounds_error=False, fill_value='extrapolate')
            final_interp = f_interp(original['wavenumber'])
            residuals = original['reflectance'] - final_interp
            residual_wavenumber = original['wavenumber']
        
        axes[1, 0].plot(residual_wavenumber, residuals, 'g-', alpha=0.7)
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('波数 (cm$^{-1}$)')
        axes[1, 0].set_ylabel('残差 (原始 - 处理后)')
        axes[1, 0].set_title(f'残差分析 (均值: {np.mean(residuals):.4f}, 标准差: {np.std(residuals):.4f})')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 图5: 数据点统计
        categories = ['原始数据', '异常值移除后', '最终结果']
        point_counts = [
            processing_report['original_points'],
            processing_report['steps'][1]['remaining_points'] if len(processing_report['steps']) > 1 else processing_report['original_points'],
            processing_report['final_points']
        ]
        
        axes[1, 1].bar(categories, point_counts, color=['blue', 'green', 'red'])
        axes[1, 1].set_ylabel('数据点数量')
        axes[1, 1].set_title('数据点变化')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 图6: 频域分析
        try:
            # Original data spectrum
            fft_original = np.fft.fft(original['reflectance'])
            freq_original = np.fft.fftfreq(len(original['reflectance']))
            
            # Processed data spectrum
            fft_final = np.fft.fft(final['reflectance'])
            freq_final = np.fft.fftfreq(len(final['reflectance']))
            
            # Show only positive frequencies
            pos_mask_orig = freq_original > 0
            pos_mask_final = freq_final > 0
            
            axes[1, 2].semilogy(freq_original[pos_mask_orig], np.abs(fft_original[pos_mask_orig]), 
                               'b-', alpha=0.7, label='原始数据')
            axes[1, 2].semilogy(freq_final[pos_mask_final], np.abs(fft_final[pos_mask_final]), 
                               'r-', alpha=0.8, label='处理后数据')
            axes[1, 2].set_xlabel('频率')
            axes[1, 2].set_ylabel('幅度 (对数尺度)')
            axes[1, 2].set_title('频域分析')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        except Exception as e:
            axes[1, 2].text(0.5, 0.5, f'频域分析失败\n{str(e)}', 
                           transform=axes[1, 2].transAxes, ha='center', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分析图表已保存: {save_path}")
        
        plt.show()
    
    def save_results(self, processed_data, processing_report, output_dir="savgol_preprocessing_results"):
        """
        保存处理结果
        
        参数:
        processed_data: 处理后的数据字典
        processing_report: 处理报告字典
        output_dir: 输出目录路径
        """
        import os
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        dataset_name = processing_report['dataset_name']
        
        # 保存处理后的数据
        result_df = pd.DataFrame({
            'Wavenumber': processed_data['wavenumber'],
            'Reflectance': processed_data['reflectance']
        })
        
        excel_path = os.path.join(output_dir, f"{dataset_name}_savgol_preprocessed.xlsx")
        result_df.to_excel(excel_path, index=False)
        print(f"处理后数据已保存: {excel_path}")
        
        # 从处理步骤中获取原始信噪比
        original_snr = 'N/A'
        for step in processing_report['steps']:
            if 'original_snr' in step:
                original_snr = f"{step['original_snr']:.2f}"
                break
        
        # 保存处理报告
        report_df = pd.DataFrame({
            'Item': ['数据集名称', '原始数据点', '最终数据点', '移除数据点', '移除比例(%)', 
                   '原始信噪比', '最终信噪比', '信噪比改善倍数'],
            'Value': [processing_report['dataset_name'], 
                  processing_report['original_points'],
                  processing_report['final_points'],
                  processing_report['total_removed'],
                  f"{processing_report['total_removed']/processing_report['original_points']*100:.1f}",
                  original_snr,
                  f"{processing_report['final_snr']:.2f}",
                  f"{processing_report['total_improvement']:.2f}"]
        })
        
        report_path = os.path.join(output_dir, f"{dataset_name}_processing_report.xlsx")
        report_df.to_excel(report_path, index=False)
        print(f"处理报告已保存: {report_path}")
        
        return excel_path, report_path


def main():
    """
    Savitzky-Golay预处理主函数：演示Savitzky-Golay预处理方法的使用
    """
    print("Savitzky-Golay光谱数据预处理方法演示")
    print("=" * 60)
    
    # 初始化预处理器
    preprocessor = SavitzkyGolayPreprocessor(window_length=11, polyorder=3)
    
    # 数据文件路径
    file_paths = [
        '../01_原始数据/附件1.xlsx',
        '../01_原始数据/附件2.xlsx',
        '../01_原始数据/附件3.xlsx',
        '../01_原始数据/附件4.xlsx'
    ]
    
    # 处理每个数据集
    all_reports = []
    
    for i, file_path in enumerate(file_paths, 1):
        dataset_name = f"附件{i}"
        print(f"\n{'='*60}")
        print(f"处理数据集: {dataset_name}")
        print(f"{'='*60}")
        
        # 加载数据
        data = preprocessor.load_data(file_path)
        if data is None:
            print(f"跳过 {dataset_name}: 数据加载失败")
            continue
        
        # 综合预处理
        processed_data, report = preprocessor.comprehensive_preprocess(
            data['wavenumber'], data['reflectance'], dataset_name
        )
        
        # 绘制分析图表
        plot_path = f"{dataset_name}_savgol_preprocessing_analysis.png"
        preprocessor.plot_analysis(processed_data, report, plot_path)
        
        # 保存结果
        preprocessor.save_results(processed_data, report)
        
        all_reports.append(report)
    
    # 生成总结报告
    print("\n" + "=" * 60)
    print("Savitzky-Golay预处理方法总结报告")
    print("=" * 60)
    
    for report in all_reports:
        print(f"\n{report['dataset_name']}:")
        print(f"  数据点: {report['original_points']} → {report['final_points']} (移除 {report['total_removed']})")
        print(f"  信噪比改善: {report['total_improvement']:.2f}x")
        print(f"  最终信噪比: {report['final_snr']:.2f}")
    
    print("\nSavitzky-Golay预处理完成!")
    print("\n主要特点:")
    print("1. 使用IQR方法检测和移除异常值")
    print("2. 应用Savitzky-Golay滤波器进行平滑")
    print("3. 使用低通滤波器降低高频噪声")
    print("4. 保持光谱特征的同时提高信噪比")
    print("5. 提供全面的分析和可视化")


if __name__ == "__main__":
    main()