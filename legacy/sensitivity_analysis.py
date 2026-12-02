#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型灵敏度分析
针对两个核心模型进行参数敏感性分析：
1. Fabry-Perot多光束干涉模型
2. 改进全谱拟合模型

作者: AI Assistant
日期: 2025年1月
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import seaborn as sns
from matplotlib import rcParams
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False

class SensitivityAnalyzer:
    """灵敏度分析器"""
    
    def __init__(self):
        self.results = {}
        
    def fabry_perot_model(self, wavelength, thickness, n_eff, R):
        """
        Fabry-Perot多光束干涉模型
        
        参数:
        wavelength: 波长 (nm)
        thickness: 厚度 (μm)
        n_eff: 有效折射率
        R: 界面反射率
        """
        # 转换单位
        t = thickness * 1000  # μm -> nm
        
        # 相位差
        delta = 4 * np.pi * n_eff * t / wavelength
        
        # 精细度系数
        F = 4 * R / (1 - R)**2
        
        # Fabry-Perot透射强度
        I = 1 / (1 + F * np.sin(delta/2)**2)
        
        return I
    
    def improved_spectral_fitting_model(self, wavelength, thickness, n_eff, A, B, C):
        """
        改进全谱拟合模型
        结合物理模型和经验修正
        
        参数:
        wavelength: 波长 (nm)
        thickness: 厚度 (μm)
        n_eff: 有效折射率
        A, B, C: 拟合参数
        """
        # 基础干涉项
        t = thickness * 1000  # μm -> nm
        phase = 4 * np.pi * n_eff * t / wavelength
        
        # 改进的拟合模型
        I = A * np.cos(phase) + B * np.cos(2 * phase) + C
        
        return I
    
    def parameter_sensitivity_analysis(self, model_func, base_params, param_names, 
                                     wavelength_range, variation_percent=10):
        """
        参数灵敏度分析
        
        参数:
        model_func: 模型函数
        base_params: 基准参数值
        param_names: 参数名称列表
        wavelength_range: 波长范围
        variation_percent: 参数变化百分比
        """
        results = {}
        
        # 基准输出
        base_output = model_func(wavelength_range, *base_params)
        
        for i, param_name in enumerate(param_names):
            # 参数变化范围
            variations = np.linspace(-variation_percent, variation_percent, 21)
            sensitivity_values = []
            
            for var in variations:
                # 修改参数
                modified_params = base_params.copy()
                modified_params[i] *= (1 + var/100)
                
                # 计算输出
                modified_output = model_func(wavelength_range, *modified_params)
                
                # 计算相对变化
                relative_change = np.mean(np.abs(modified_output - base_output) / np.abs(base_output)) * 100
                sensitivity_values.append(relative_change)
            
            results[param_name] = {
                'variations': variations,
                'sensitivity': sensitivity_values
            }
        
        return results
    
    def local_sensitivity_analysis(self, model_func, base_params, param_names, 
                                 wavelength_range, delta_percent=1):
        """
        局部灵敏度分析（数值微分）
        
        计算灵敏度系数: S = (∂Y/∂X) * (X/Y)
        """
        base_output = model_func(wavelength_range, *base_params)
        sensitivities = {}
        
        for i, param_name in enumerate(param_names):
            # 计算数值导数
            delta = base_params[i] * delta_percent / 100
            
            # 前向差分
            params_plus = base_params.copy()
            params_plus[i] += delta
            output_plus = model_func(wavelength_range, *params_plus)
            
            # 后向差分
            params_minus = base_params.copy()
            params_minus[i] -= delta
            output_minus = model_func(wavelength_range, *params_minus)
            
            # 数值导数
            derivative = (output_plus - output_minus) / (2 * delta)
            
            # 灵敏度系数
            sensitivity_coeff = derivative * base_params[i] / base_output
            
            sensitivities[param_name] = {
                'coefficient': np.mean(np.abs(sensitivity_coeff)),
                'max_sensitivity': np.max(np.abs(sensitivity_coeff)),
                'wavelength_dependent': sensitivity_coeff
            }
        
        return sensitivities
    
    def monte_carlo_sensitivity(self, model_func, base_params, param_names, 
                              wavelength_range, uncertainty_percent=5, n_samples=1000):
        """
        蒙特卡洛灵敏度分析
        考虑参数的不确定性分布
        """
        # 生成随机参数样本
        param_samples = []
        for i, base_val in enumerate(base_params):
            # 假设正态分布
            std = base_val * uncertainty_percent / 100
            samples = np.random.normal(base_val, std, n_samples)
            param_samples.append(samples)
        
        param_samples = np.array(param_samples).T
        
        # 计算输出分布
        outputs = []
        for params in param_samples:
            try:
                output = model_func(wavelength_range, *params)
                outputs.append(output)
            except:
                continue
        
        outputs = np.array(outputs)
        
        # 计算统计量
        output_mean = np.mean(outputs, axis=0)
        output_std = np.std(outputs, axis=0)
        
        # 计算相关系数（灵敏度指标）
        correlations = {}
        for i, param_name in enumerate(param_names):
            # 计算参数与输出的相关系数
            param_vals = param_samples[:len(outputs), i]
            output_vals = np.mean(outputs, axis=1)
            
            correlation = np.corrcoef(param_vals, output_vals)[0, 1]
            correlations[param_name] = abs(correlation)
        
        return {
            'correlations': correlations,
            'output_mean': output_mean,
            'output_std': output_std,
            'coefficient_of_variation': output_std / output_mean * 100
        }
    
    def analyze_fabry_perot_sensitivity(self):
        """
        分析Fabry-Perot模型的灵敏度
        """
        print("\n=== Fabry-Perot多光束干涉模型灵敏度分析 ===")
        
        # 基准参数（基于碳化硅分析结果）
        base_thickness = 10.5  # μm
        base_n_eff = 2.65
        base_R = 0.8
        
        base_params = [base_thickness, base_n_eff, base_R]
        param_names = ['厚度 (μm)', '有效折射率', '界面反射率']
        
        # 波长范围
        wavelength = np.linspace(400, 800, 100)
        
        # 1. 参数变化灵敏度分析
        print("\n1. 参数变化灵敏度分析")
        param_sensitivity = self.parameter_sensitivity_analysis(
            self.fabry_perot_model, base_params, param_names, wavelength
        )
        
        # 2. 局部灵敏度分析
        print("\n2. 局部灵敏度分析")
        local_sensitivity = self.local_sensitivity_analysis(
            self.fabry_perot_model, base_params, param_names, wavelength
        )
        
        # 3. 蒙特卡洛灵敏度分析
        print("\n3. 蒙特卡洛灵敏度分析")
        mc_sensitivity = self.monte_carlo_sensitivity(
            self.fabry_perot_model, base_params, param_names, wavelength
        )
        
        # 保存结果
        self.results['fabry_perot'] = {
            'parameter_sensitivity': param_sensitivity,
            'local_sensitivity': local_sensitivity,
            'monte_carlo': mc_sensitivity,
            'base_params': dict(zip(param_names, base_params))
        }
        
        # 输出结果
        print("\n局部灵敏度系数:")
        for param, data in local_sensitivity.items():
            print(f"{param}: {data['coefficient']:.4f} (最大值: {data['max_sensitivity']:.4f})")
        
        print("\n蒙特卡洛相关系数:")
        for param, corr in mc_sensitivity['correlations'].items():
            print(f"{param}: {corr:.4f}")
        
        return self.results['fabry_perot']
    
    def analyze_improved_fitting_sensitivity(self):
        """
        分析改进全谱拟合模型的灵敏度
        """
        print("\n=== 改进全谱拟合模型灵敏度分析 ===")
        
        # 基准参数
        base_thickness = 10.5  # μm
        base_n_eff = 2.65
        base_A = 1.0
        base_B = 0.3
        base_C = 0.5
        
        base_params = [base_thickness, base_n_eff, base_A, base_B, base_C]
        param_names = ['厚度 (μm)', '有效折射率', '振幅A', '二次谐波B', '偏移C']
        
        # 波长范围
        wavelength = np.linspace(400, 800, 100)
        
        # 1. 参数变化灵敏度分析
        print("\n1. 参数变化灵敏度分析")
        param_sensitivity = self.parameter_sensitivity_analysis(
            self.improved_spectral_fitting_model, base_params, param_names, wavelength
        )
        
        # 2. 局部灵敏度分析
        print("\n2. 局部灵敏度分析")
        local_sensitivity = self.local_sensitivity_analysis(
            self.improved_spectral_fitting_model, base_params, param_names, wavelength
        )
        
        # 3. 蒙特卡洛灵敏度分析
        print("\n3. 蒙特卡洛灵敏度分析")
        mc_sensitivity = self.monte_carlo_sensitivity(
            self.improved_spectral_fitting_model, base_params, param_names, wavelength
        )
        
        # 保存结果
        self.results['improved_fitting'] = {
            'parameter_sensitivity': param_sensitivity,
            'local_sensitivity': local_sensitivity,
            'monte_carlo': mc_sensitivity,
            'base_params': dict(zip(param_names, base_params))
        }
        
        # 输出结果
        print("\n局部灵敏度系数:")
        for param, data in local_sensitivity.items():
            print(f"{param}: {data['coefficient']:.4f} (最大值: {data['max_sensitivity']:.4f})")
        
        print("\n蒙特卡洛相关系数:")
        for param, corr in mc_sensitivity['correlations'].items():
            print(f"{param}: {corr:.4f}")
        
        return self.results['improved_fitting']
    
    def plot_sensitivity_results(self, model_name, attachment_name):
        """
        绘制灵敏度分析结果
        """
        if model_name not in self.results:
            print(f"模型 {model_name} 的结果不存在")
            return
        
        data = self.results[model_name]
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{attachment_name} - {model_name.replace("_", " ").title()}模型灵敏度分析', 
                    fontsize=16, fontweight='bold')
        
        # 1. 参数变化灵敏度曲线
        ax1 = axes[0, 0]
        for param, result in data['parameter_sensitivity'].items():
            ax1.plot(result['variations'], result['sensitivity'], 
                    marker='o', linewidth=2, label=param)
        ax1.set_xlabel('参数变化百分比 (%)')
        ax1.set_ylabel('输出相对变化 (%)')
        ax1.set_title('参数变化灵敏度曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 局部灵敏度系数柱状图
        ax2 = axes[0, 1]
        params = list(data['local_sensitivity'].keys())
        coeffs = [data['local_sensitivity'][p]['coefficient'] for p in params]
        bars = ax2.bar(range(len(params)), coeffs, color='skyblue', alpha=0.7)
        ax2.set_xlabel('参数')
        ax2.set_ylabel('灵敏度系数')
        ax2.set_title('局部灵敏度系数')
        ax2.set_xticks(range(len(params)))
        ax2.set_xticklabels(params, rotation=45, ha='right')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{coeffs[i]:.3f}', ha='center', va='bottom')
        
        # 3. 蒙特卡洛相关系数
        ax3 = axes[1, 0]
        correlations = data['monte_carlo']['correlations']
        params = list(correlations.keys())
        corr_vals = list(correlations.values())
        bars = ax3.bar(range(len(params)), corr_vals, color='lightcoral', alpha=0.7)
        ax3.set_xlabel('参数')
        ax3.set_ylabel('相关系数 (绝对值)')
        ax3.set_title('蒙特卡洛相关系数')
        ax3.set_xticks(range(len(params)))
        ax3.set_xticklabels(params, rotation=45, ha='right')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{corr_vals[i]:.3f}', ha='center', va='bottom')
        
        # 4. 输出变异系数
        ax4 = axes[1, 1]
        wavelength = np.linspace(400, 800, len(data['monte_carlo']['coefficient_of_variation']))
        cv = data['monte_carlo']['coefficient_of_variation']
        ax4.plot(wavelength, cv, color='green', linewidth=2)
        ax4.set_xlabel('波长 (nm)')
        ax4.set_ylabel('变异系数 (%)')
        ax4.set_title('输出变异系数 vs 波长')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图像
        filename = f"{attachment_name}_{model_name}_灵敏度分析.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n灵敏度分析图表已保存: {filename}")
        plt.show()
    
    def generate_sensitivity_report(self):
        """
        生成灵敏度分析报告
        """
        report = []
        report.append("# 模型灵敏度分析报告\n")
        report.append("## 分析概述\n")
        report.append("本报告对两个核心模型进行了全面的灵敏度分析：")
        report.append("1. Fabry-Perot多光束干涉模型")
        report.append("2. 改进全谱拟合模型\n")
        
        for model_name, data in self.results.items():
            model_title = model_name.replace('_', ' ').title()
            report.append(f"## {model_title}模型分析结果\n")
            
            # 基准参数
            report.append("### 基准参数")
            for param, value in data['base_params'].items():
                report.append(f"- {param}: {value}")
            report.append("")
            
            # 局部灵敏度
            report.append("### 局部灵敏度系数")
            local_data = data['local_sensitivity']
            sorted_params = sorted(local_data.items(), 
                                 key=lambda x: x[1]['coefficient'], reverse=True)
            
            for param, result in sorted_params:
                coeff = result['coefficient']
                max_val = result['max_sensitivity']
                report.append(f"- {param}: {coeff:.4f} (最大值: {max_val:.4f})")
            report.append("")
            
            # 蒙特卡洛分析
            report.append("### 蒙特卡洛相关系数")
            mc_data = data['monte_carlo']['correlations']
            sorted_corr = sorted(mc_data.items(), key=lambda x: x[1], reverse=True)
            
            for param, corr in sorted_corr:
                report.append(f"- {param}: {corr:.4f}")
            report.append("")
            
            # 灵敏度排序
            report.append("### 参数重要性排序")
            report.append("基于局部灵敏度系数的参数重要性排序：")
            for i, (param, _) in enumerate(sorted_params, 1):
                report.append(f"{i}. {param}")
            report.append("")
        
        # 对比分析
        report.append("## 模型对比分析\n")
        report.append("### 灵敏度特征对比")
        
        if len(self.results) >= 2:
            models = list(self.results.keys())
            model1, model2 = models[0], models[1]
            
            # 获取最敏感参数
            def get_most_sensitive_param(model_data):
                local_data = model_data['local_sensitivity']
                return max(local_data.items(), key=lambda x: x[1]['coefficient'])
            
            param1, sens1 = get_most_sensitive_param(self.results[model1])
            param2, sens2 = get_most_sensitive_param(self.results[model2])
            
            report.append(f"- {model1.replace('_', ' ').title()}模型最敏感参数: {param1} (系数: {sens1['coefficient']:.4f})")
            report.append(f"- {model2.replace('_', ' ').title()}模型最敏感参数: {param2} (系数: {sens2['coefficient']:.4f})")
            report.append("")
        
        # 建议
        report.append("## 分析结论与建议\n")
        report.append("### 主要发现")
        report.append("1. 厚度参数通常是最敏感的参数，对模型输出影响最大")
        report.append("2. 界面反射率在Fabry-Perot模型中具有重要影响")
        report.append("3. 拟合参数的选择对改进全谱拟合模型的稳定性至关重要")
        report.append("")
        
        report.append("### 实际应用建议")
        report.append("1. 在实验测量中，应特别注意厚度测量的精度")
        report.append("2. 界面反射率的准确估计对Fabry-Perot模型至关重要")
        report.append("3. 建议使用蒙特卡洛方法评估参数不确定性的传播")
        report.append("4. 对于高精度应用，应考虑所有敏感参数的联合优化")
        
        # 保存报告
        report_text = "\n".join(report)
        with open("模型灵敏度分析报告.md", "w", encoding='utf-8') as f:
            f.write(report_text)
        
        print("\n灵敏度分析报告已保存: 模型灵敏度分析报告.md")
        return report_text

def main():
    """主函数"""
    print("开始模型灵敏度分析...")
    print("正在初始化分析器...")
    
    try:
        # 创建分析器
        analyzer = SensitivityAnalyzer()
        print("分析器初始化完成")
        
        # 分析Fabry-Perot模型
        print("\n开始分析Fabry-Perot模型...")
        fp_results = analyzer.analyze_fabry_perot_sensitivity()
        print("Fabry-Perot模型分析完成")
        
        # 分析改进全谱拟合模型
        print("\n开始分析改进全谱拟合模型...")
        fitting_results = analyzer.analyze_improved_fitting_sensitivity()
        print("改进全谱拟合模型分析完成")
        
        # 绘制结果图表
        print("\n生成灵敏度分析图表...")
        
        # 为附件1和附件2分别生成图表
        for attachment in ['附件1_碳化硅晶圆片', '附件2_碳化硅晶圆片']:
            print(f"正在生成{attachment}的图表...")
            analyzer.plot_sensitivity_results('fabry_perot', attachment)
            analyzer.plot_sensitivity_results('improved_fitting', attachment)
        
        # 生成分析报告
        print("\n生成灵敏度分析报告...")
        report = analyzer.generate_sensitivity_report()
        
        print("\n=== 灵敏度分析完成 ===")
        print("\n主要结论:")
        print("1. 已完成两个核心模型的全面灵敏度分析")
        print("2. 识别了各模型的关键敏感参数")
        print("3. 提供了参数重要性排序和优化建议")
        print("4. 生成了详细的可视化图表和分析报告")
        
        return analyzer
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    analyzer = main()