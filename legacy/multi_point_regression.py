import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和数学符号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['font.family'] = ['sans-serif']

class MultiPointRegression:
    """
    多点回归法实现类
    
    基本原理：
    对于薄膜干涉，相邻极值点满足线性关系：
    y_k = 2dx_k + c
    
    其中：
    - y_k = m_k (极值点序号)
    - x_k = n_f(ν_mk) * cos(θ_f(ν_mk)) * ν_mk
    - d 为薄膜厚度
    - c 为常数项
    
    通过最小二乘回归估计斜率 β，进而得到厚度：d = β/2
    """
    
    def __init__(self, n_air=1.0, n_substrate=3.2, incident_angle=10):
        """
        初始化参数
        
        Parameters:
        - n_air: 空气折射率
        - n_substrate: 衬底折射率
        - incident_angle: 入射角度 (度)
        """
        self.n_air = n_air
        self.n_substrate = n_substrate
        self.incident_angle = np.radians(incident_angle)
        
    def estimate_film_refractive_index(self, wavenumber, reflectance):
        """
        估计薄膜折射率
        
        方法：基于反射率的极值比估计
        """
        # 寻找极大值和极小值
        peaks, _ = find_peaks(reflectance, height=np.percentile(reflectance, 70), distance=30)
        valleys, _ = find_peaks(-reflectance, height=-np.percentile(reflectance, 30), distance=30)
        
        if len(peaks) > 0 and len(valleys) > 0:
            R_max = np.mean(reflectance[peaks])
            R_min = np.mean(reflectance[valleys])
            
            # 基于反射率对比度估计折射率
            # 简化公式：n_f ≈ sqrt(R_max/R_min) * n_substrate
            if R_min > 0:
                n_film_est = np.sqrt(R_max / R_min) * 0.8  # 经验修正因子
                n_film_est = np.clip(n_film_est, 2.0, 4.0)  # 合理范围限制
            else:
                n_film_est = 2.65  # SiC典型值
        else:
            n_film_est = 2.65
            
        print(f"估计薄膜折射率: {n_film_est:.3f}")
        return n_film_est
    
    def detect_extrema_points(self, wavenumber, reflectance, min_distance=30):
        """
        检测波峰和波谷点
        
        Parameters:
        - wavenumber: 波数数组
        - reflectance: 反射率数组
        - min_distance: 最小间距
        
        Returns:
        - extrema_data: 极值点数据DataFrame
        """
        print(f"\n检测极值点...")
        
        # 检测波峰
        peaks, peak_props = find_peaks(
            reflectance, 
            height=np.percentile(reflectance, 60),
            distance=min_distance,
            prominence=0.01
        )
        
        # 检测波谷
        valleys, valley_props = find_peaks(
            -reflectance, 
            height=-np.percentile(reflectance, 40),
            distance=min_distance,
            prominence=0.01
        )
        
        print(f"检测到 {len(peaks)} 个波峰, {len(valleys)} 个波谷")
        
        # 合并极值点数据
        extrema_points = []
        
        # 添加波峰数据
        for i, peak_idx in enumerate(peaks):
            extrema_points.append({
                'index': peak_idx,
                'wavenumber': wavenumber[peak_idx],
                'reflectance': reflectance[peak_idx],
                'type': 'peak',
                'order': i + 1
            })
        
        # 添加波谷数据
        for i, valley_idx in enumerate(valleys):
            extrema_points.append({
                'index': valley_idx,
                'wavenumber': wavenumber[valley_idx],
                'reflectance': reflectance[valley_idx],
                'type': 'valley',
                'order': i + 1
            })
        
        # 转换为DataFrame并按波数排序
        extrema_df = pd.DataFrame(extrema_points)
        if not extrema_df.empty:
            extrema_df = extrema_df.sort_values('wavenumber').reset_index(drop=True)
            # 重新编号
            extrema_df['global_order'] = range(1, len(extrema_df) + 1)
        
        return extrema_df
    
    def calculate_regression_variables(self, extrema_df, n_film):
        """
        计算回归变量
        
        根据多点回归法理论：
        y_k = m_k (极值点序号)
        x_k = n_f(ν_mk) * cos(θ_f(ν_mk)) * ν_mk
        
        Parameters:
        - extrema_df: 极值点数据
        - n_film: 薄膜折射率
        
        Returns:
        - regression_data: 回归数据DataFrame
        """
        print(f"\n计算回归变量...")
        
        regression_points = []
        
        for _, row in extrema_df.iterrows():
            wavenumber = row['wavenumber']
            global_order = row['global_order']
            
            # 计算薄膜中的折射角
            sin_theta1 = np.sin(self.incident_angle)
            sin_theta2 = self.n_air * sin_theta1 / n_film
            sin_theta2 = np.clip(sin_theta2, -1, 1)  # 防止数值错误
            cos_theta2 = np.sqrt(1 - sin_theta2**2)
            
            # 计算x_k = n_f * cos(θ_f) * ν_mk
            x_k = n_film * cos_theta2 * wavenumber * 1e-4  # 转换单位 cm^-1 -> cm
            
            # y_k = m_k (极值点序号)
            y_k = global_order
            
            regression_points.append({
                'wavenumber': wavenumber,
                'x_k': x_k,
                'y_k': y_k,
                'type': row['type'],
                'reflectance': row['reflectance']
            })
        
        regression_df = pd.DataFrame(regression_points)
        
        print(f"回归数据点数: {len(regression_df)}")
        print(f"x_k 范围: {regression_df['x_k'].min():.6f} - {regression_df['x_k'].max():.6f}")
        print(f"y_k 范围: {regression_df['y_k'].min()} - {regression_df['y_k'].max()}")
        
        return regression_df
    
    def perform_linear_regression(self, regression_df, method='sklearn'):
        """
        执行线性回归
        
        模型：y_k = 2d * x_k + c
        其中斜率 β = 2d，因此厚度 d = β/2
        
        Parameters:
        - regression_df: 回归数据
        - method: 回归方法 ('sklearn' 或 'scipy')
        
        Returns:
        - result: 回归结果字典
        """
        print(f"\n执行线性回归 (方法: {method})...")
        
        X = regression_df['x_k'].values.reshape(-1, 1)
        y = regression_df['y_k'].values
        
        if method == 'sklearn':
            # 使用sklearn进行回归
            model = LinearRegression()
            model.fit(X, y)
            
            slope = model.coef_[0]
            intercept = model.intercept_
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            
        else:
            # 使用scipy进行回归
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                regression_df['x_k'], regression_df['y_k']
            )
            y_pred = slope * regression_df['x_k'] + intercept
            r2 = r_value**2
        
        # 计算厚度
        thickness = slope / 2.0  # d = β/2
        
        # 计算统计指标
        residuals = y - y_pred
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        
        result = {
            'slope': slope,
            'intercept': intercept,
            'thickness': thickness,
            'r_squared': r2,
            'rmse': rmse,
            'mae': mae,
            'y_pred': y_pred,
            'residuals': residuals,
            'n_points': len(regression_df),
            'method': method
        }
        
        print(f"回归结果:")
        print(f"  斜率 β: {slope:.6f}")
        print(f"  截距 c: {intercept:.3f}")
        print(f"  厚度 d: {thickness:.3f} μm")
        print(f"  R²: {r2:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        return result
    
    def robust_regression(self, regression_df):
        """
        鲁棒回归（去除异常值）
        
        使用RANSAC算法或基于残差的异常值检测
        """
        from sklearn.linear_model import RANSACRegressor
        
        print(f"\n执行鲁棒回归...")
        
        X = regression_df['x_k'].values.reshape(-1, 1)
        y = regression_df['y_k'].values
        
        # RANSAC回归
        ransac = RANSACRegressor(
            estimator=LinearRegression(),
            min_samples=max(2, len(X) // 3),
            residual_threshold=2.0,
            random_state=42
        )
        
        ransac.fit(X, y)
        
        # 获取内点
        inlier_mask = ransac.inlier_mask_
        outlier_mask = np.logical_not(inlier_mask)
        
        slope = ransac.estimator_.coef_[0]
        intercept = ransac.estimator_.intercept_
        thickness = slope / 2.0
        
        y_pred = ransac.predict(X)
        r2 = r2_score(y, y_pred)
        
        print(f"RANSAC回归结果:")
        print(f"  内点数量: {np.sum(inlier_mask)}/{len(X)}")
        print(f"  异常点数量: {np.sum(outlier_mask)}")
        print(f"  厚度: {thickness:.3f} μm")
        print(f"  R²: {r2:.4f}")
        
        return {
            'slope': slope,
            'intercept': intercept,
            'thickness': thickness,
            'r_squared': r2,
            'inlier_mask': inlier_mask,
            'outlier_mask': outlier_mask,
            'y_pred': y_pred,
            'method': 'RANSAC'
        }
    
    def plot_regression_analysis(self, wavenumber, reflectance, extrema_df, regression_df, result, title="多点回归法分析"):
        """
        绘制回归分析结果
        
        Parameters:
        - wavenumber: 原始波数数据
        - reflectance: 原始反射率数据
        - extrema_df: 极值点数据
        - regression_df: 回归数据
        - result: 回归结果
        - title: 图表标题
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 图1：原始光谱和极值点
        ax1.plot(wavenumber, reflectance, 'b-', linewidth=1, alpha=0.7, label='反射率谱')
        
        # 标记波峰和波谷
        peaks_df = extrema_df[extrema_df['type'] == 'peak']
        valleys_df = extrema_df[extrema_df['type'] == 'valley']
        
        if not peaks_df.empty:
            ax1.scatter(peaks_df['wavenumber'], peaks_df['reflectance'], 
                       color='red', marker='o', s=50, label=f'波峰 ({len(peaks_df)}个)', zorder=5)
        
        if not valleys_df.empty:
            ax1.scatter(valleys_df['wavenumber'], valleys_df['reflectance'], 
                       color='blue', marker='o', s=50, label=f'波谷 ({len(valleys_df)}个)', zorder=5)
        
        ax1.set_xlabel('波数 (cm$^{-1}$)')
        ax1.set_ylabel('反射率')
        ax1.set_title('光谱数据与极值点检测')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2：线性回归拟合
        ax2.scatter(regression_df['x_k'], regression_df['y_k'], 
                   c=['red' if t=='peak' else 'blue' for t in regression_df['type']], 
                   alpha=0.7, s=50)
        ax2.plot(regression_df['x_k'], result['y_pred'], 'k-', linewidth=2, 
                label=f'拟合直线: y = {result["slope"]:.2f}x + {result["intercept"]:.3f}')

        ax2.set_xlabel('$x_k = n_f \\times \\cos(\\theta_f) \\times \\tilde{\\nu}_{mk}$ (cm$^{-1}$)')
        ax2.set_ylabel('$y_k = m_k$ (极值点序号)')
        ax2.set_title(f'多点线性回归\n厚度: {result["thickness"]:.3f} μm, $R^2$ = {result["r_squared"]:.4f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 图3：残差分析
        ax3.scatter(regression_df['x_k'], result['residuals'], alpha=0.7)
        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax3.set_xlabel('$x_k = n_f \\times \\cos(\\theta_f) \\times \\tilde{\\nu}_{mk}$ (cm$^{-1}$)')
        ax3.set_ylabel('残差 (y_实际 - y_拟合)')
        ax3.set_title(f'残差分析\nRMSE = {result["rmse"]:.4f}, MAE = {result["mae"]:.4f}')
        ax3.grid(True, alpha=0.3)
        
        # 图4：残差直方图
        residual_mean = np.mean(result['residuals'])
        residual_std = np.std(result['residuals'])
        
        ax4.hist(result['residuals'], bins=min(20, len(result['residuals'])//2), 
                alpha=0.7, color='green', edgecolor='black')
        ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        ax4.set_xlabel('残差值')
        ax4.set_ylabel('频次')
        
        # 修复均值显示问题
        mean_str = f'{residual_mean:.3f}' if abs(residual_mean) >= 0.001 else '0.000'
        ax4.set_title(f'残差分布\n均值 = {mean_str}, 标准差 = {residual_std:.4f}')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        # 保存图像文件
        filename = title.replace(' ', '').replace('多点回归法分析结果', '') + '.png'
        if filename.startswith('.png'):
            filename = '多点回归法分析结果' + filename
        plt.savefig(f'多点回归法分析结果（{filename.replace(".png", "")}）.png', dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形以释放内存
        
        return fig
    
    def analyze_dataset(self, wavenumber, reflectance, dataset_name):
        """
        分析单个数据集
        
        Parameters:
        - wavenumber: 波数数组
        - reflectance: 反射率数组
        - dataset_name: 数据集名称
        
        Returns:
        - analysis_result: 分析结果字典
        """
        print(f"\n{'='*70}")
        print(f"多点回归法分析 - {dataset_name}")
        print(f"{'='*70}")
        
        print(f"数据概况:")
        print(f"  数据点数: {len(wavenumber)}")
        print(f"  波数范围: {wavenumber.min():.1f} - {wavenumber.max():.1f} cm^-1")
        print(f"  反射率范围: {reflectance.min():.3f} - {reflectance.max():.3f}")
        
        # 步骤1：估计薄膜折射率
        n_film = self.estimate_film_refractive_index(wavenumber, reflectance)
        
        # 步骤2：检测极值点
        extrema_df = self.detect_extrema_points(wavenumber, reflectance)
        
        if extrema_df.empty or len(extrema_df) < 3:
            print(f"错误：检测到的极值点数量不足 ({len(extrema_df)}个)，无法进行回归分析")
            return {'success': False, 'error': '极值点数量不足'}
        
        # 步骤3：计算回归变量
        regression_df = self.calculate_regression_variables(extrema_df, n_film)
        
        # 步骤4：执行线性回归
        result_sklearn = self.perform_linear_regression(regression_df, method='sklearn')
        result_scipy = self.perform_linear_regression(regression_df, method='scipy')
        
        # 步骤5：鲁棒回归（可选）
        if len(regression_df) >= 6:  # 足够的数据点才进行鲁棒回归
            result_robust = self.robust_regression(regression_df)
        else:
            result_robust = None
        
        # 选择最佳结果
        results = [result_sklearn, result_scipy]
        if result_robust:
            results.append(result_robust)
        
        best_result = max(results, key=lambda x: x['r_squared'])
        
        print(f"\n最佳回归结果 ({best_result['method']}):")
        print(f"  厚度: {best_result['thickness']:.3f} μm")
        print(f"  R²: {best_result['r_squared']:.4f}")
        print(f"  RMSE: {best_result['rmse']:.4f}")
        
        # 步骤6：绘制分析结果
        self.plot_regression_analysis(
            wavenumber, reflectance, extrema_df, regression_df, best_result,
            title=f"{dataset_name} 多点回归法分析结果"
        )
        
        # 保存详细结果
        detailed_results = {
            'dataset_name': dataset_name,
            'n_film_estimated': n_film,
            'extrema_points': len(extrema_df),
            'regression_points': len(regression_df),
            'thickness': best_result['thickness'],
            'r_squared': best_result['r_squared'],
            'rmse': best_result['rmse'],
            'mae': best_result['mae'],
            'slope': best_result['slope'],
            'intercept': best_result['intercept'],
            'method': best_result['method'],
            'success': True
        }
        
        # 保存极值点数据
        extrema_df.to_excel(f'{dataset_name}_极值点数据.xlsx', index=False)
        
        # 保存回归数据
        regression_detailed = regression_df.copy()
        regression_detailed['y_pred'] = best_result['y_pred']
        regression_detailed['residuals'] = best_result['residuals']
        regression_detailed.to_excel(f'{dataset_name}_回归分析数据.xlsx', index=False)
        
        print(f"\n详细数据已保存:")
        print(f"  极值点数据: '{dataset_name}_极值点数据.xlsx'")
        print(f"  回归分析数据: '{dataset_name}_回归分析数据.xlsx'")
        
        return detailed_results

def read_data_files():
    """
    读取四个附件数据文件
    """
    try:
        datasets = []
        names = ['附件1', '附件2', '附件3', '附件4']
        
        for i, name in enumerate(names, 1):
            data = pd.read_excel(f'附件{i}.xlsx', header=None, names=['wavenumber', 'reflectance'])
            
            # 数据清洗
            data['wavenumber'] = pd.to_numeric(data['wavenumber'], errors='coerce')
            data['reflectance'] = pd.to_numeric(data['reflectance'], errors='coerce')
            data = data.dropna()
            
            datasets.append(data)
            print(f"{name}: {len(data)} 个数据点")
        
        return datasets
    except Exception as e:
        print(f"读取数据文件时出错: {e}")
        return None

def main():
    """
    主函数：多点回归法分析流程
    """
    print("碳化硅外延层厚度确定 - 多点回归法")
    print("="*70)
    
    # 读取数据
    datasets = read_data_files()
    if datasets is None:
        return
    
    # 分析参数
    dataset_names = ['附件1', '附件2', '附件3', '附件4']
    incident_angles = [10, 15, 10, 15]  # 对应的入射角
    material_types = ['SiC', 'SiC', 'Si', 'Si']  # 材料类型
    
    results = []
    
    # 分析碳化硅数据（附件1和2）
    for i in [0, 1]:  # 只分析附件1和2
        # 提取数据
        wavenumber = datasets[i]['wavenumber'].values
        reflectance = datasets[i]['reflectance'].values / 100.0  # 转换为0-1范围
        
        # 创建回归分析对象
        regressor = MultiPointRegression(incident_angle=incident_angles[i])
        
        # 执行分析
        result = regressor.analyze_dataset(wavenumber, reflectance, dataset_names[i])
        results.append(result)
    
    # 结果汇总
    print(f"\n{'='*70}")
    print("多点回归法结果汇总")
    print(f"{'='*70}")
    
    successful_results = [r for r in results if r['success']]
    
    if successful_results:
        thicknesses = [r['thickness'] for r in successful_results]
        r_squareds = [r['r_squared'] for r in successful_results]
        
        mean_thickness = np.mean(thicknesses)
        std_thickness = np.std(thicknesses)
        
        print(f"\n各数据集分析结果:")
        for i, result in enumerate(successful_results):
            angle = incident_angles[i]
            print(f"  {result['dataset_name']} (入射角{angle}°):")
            print(f"    厚度: {result['thickness']:.3f} μm")
            print(f"    拟合质量: R² = {result['r_squared']:.4f}, RMSE = {result['rmse']:.4f}")
            print(f"    极值点数: {result['extrema_points']}, 回归点数: {result['regression_points']}")
            print(f"    分析方法: {result['method']}")
        
        print(f"\n统计分析:")
        print(f"  平均厚度: {mean_thickness:.3f} μm")
        print(f"  标准偏差: {std_thickness:.3f} μm")
        print(f"  平均拟合质量: R² = {np.mean(r_squareds):.4f}")
        
        # 权重平均（基于拟合质量）
        if all(r > 0 for r in r_squareds):  # 确保所有R²都为正
            weights = np.array(r_squareds)
            weights = weights / np.sum(weights)
            weighted_thickness = np.sum(np.array(thicknesses) * weights)
            
            print(f"\n加权平均结果（基于R²权重）:")
            print(f"  推荐厚度: {weighted_thickness:.3f} μm")
        else:
            print(f"\n简单平均结果:")
            print(f"  推荐厚度: {mean_thickness:.3f} ± {std_thickness:.3f} μm")
        
        # 保存汇总结果
        summary_data = pd.DataFrame({
            '数据集': [r['dataset_name'] for r in successful_results],
            '入射角 (度)': [incident_angles[i] for i in range(len(successful_results))],
            '厚度 (μm)': [r['thickness'] for r in successful_results],
            '折射率估计': [r['n_film_estimated'] for r in successful_results],
            'R²': [r['r_squared'] for r in successful_results],
            'RMSE': [r['rmse'] for r in successful_results],
            'MAE': [r['mae'] for r in successful_results],
            '极值点数': [r['extrema_points'] for r in successful_results],
            '回归点数': [r['regression_points'] for r in successful_results],
            '分析方法': [r['method'] for r in successful_results]
        })
        
        summary_data.to_excel('多点回归法结果汇总.xlsx', index=False)
        print(f"\n结果汇总已保存到 '多点回归法结果汇总.xlsx'")
        
    else:
        print("所有多点回归分析都失败了，请检查数据质量和参数设置")

if __name__ == "__main__":
    main()