import pandas as pd
import numpy as np
import re
from pathlib import Path
import sys

# 将src目录添加到系统路径中，以便导入utils模块
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.encoder import CategoricalEncoder


class FeatureEngineer:
    def __init__(self):
        """特征工程类"""
        pass
        
    def extract_motor_info(self, description: str) -> dict:
        """
        从物料描述中提取电机参数信息
        """
        info = {
            'power_kw': None,
            'poles': None,
            'motor_type': None,
            'product_category': None,
            'Is_AL_Type': False  # 默认值
        }
        
        # 提取产品类别
        if '减速电机' in description or 'WG20' in description:
            info['product_category'] = '减速电机'
        elif '电机' in description:
            info['product_category'] = '电机'
        elif '成套工具' in description:
            info['product_category'] = '成套工具'
        else:
            info['product_category'] = '其他'
        
        # 提取功率
        power_match = re.search(r'(\d+(?:\.\d+)?)\s*[kK][wW]', description)
        if power_match:
            info['power_kw'] = float(power_match.group(1))
            
        # 提取极数
        poles_match = re.search(r'(\d+)\s*[Pp]', description)
        if poles_match:
            info['poles'] = int(poles_match.group(1))
            
        # 提取电机型号
        type_patterns = ['WFF1', 'WAF1', 'WG20']
        for pattern in type_patterns:
            if pattern in description:
                info['motor_type'] = pattern
                break

        # 提取是否铝制
        AL_type = ['AL','铝']
        for pattern in AL_type:
            if pattern in description:
                info['Is_AL_Type'] = True
                break
    
        return info
    
    def add_motor_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加电机相关特征"""
        # 提取电机参数信息
        motor_info_series = df['Material Description'].apply(self.extract_motor_info)
        motor_info_df = pd.json_normalize(motor_info_series)

        # 将提取的信息合并到原DataFrame
        df = pd.concat([df, motor_info_df], axis=1)
        
        # 重命名列以匹配旧逻辑（如果需要）
        df.rename(columns={
            'product_category': '产品类别',
            'power_kw': '功率_kW',
            'poles': '极数',
            'motor_type': '电机型号',
            'Is_AL_Type': '是否铝制'
        }, inplace=True)

        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加时间相关特征"""
        df_copy = df.copy()
        
        # 从Create date提取时间特征
        df_copy['order_year'] = df_copy['Create date'].dt.year
        df_copy['order_month'] = df_copy['Create date'].dt.month
        df_copy['order_quarter'] = df_copy['Create date'].dt.quarter
        df_copy['order_dayofweek'] = df_copy['Create date'].dt.dayofweek
        
        return df_copy
        
    def extract_customer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        从客户名称中提取特征
        - 客户名称长度：计算字符串长度
        注：客户行业分类已移至CategoricalEncoder中处理
        """
        df_copy = df.copy()
        
        # 计算客户名称长度
        df_copy['customer_name_length'] = df_copy['Customer'].fillna('').str.len()
        
        return df_copy

def main():
    # 示例使用
    from data.data_preprocessing import DataPreprocessor
    
    # 加载和预处理数据
    current_dir = Path(__file__).parent.parent.parent
    data_path = current_dir / "data" / "processed" / "data.csv"
    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.load_data()
    df = preprocessor.preprocess_data(df)
    
    # 特征工程
    engineer = FeatureEngineer()
    
    # 添加电机相关特征
    df_featured = engineer.add_motor_features(df)
    
    # 添加时间特征
    df_featured = engineer.add_time_features(df_featured)
    
    # 添加客户相关特征
    df_featured = engineer.extract_customer_features(df_featured)
    
    # # 统计并输出行业分布（按唯一客户统计）
    # print("\n客户行业分布统计：")
    # # 先获取每个客户的主要行业（取最常见的一个）
    # customer_primary_industry = df_featured.groupby('Customer')['customer_industry'].agg(lambda x: x.mode()[0])
    # industry_stats = customer_primary_industry.value_counts()
    # total_customers = len(customer_primary_industry)
    
    # for industry, count in industry_stats.items():
    #     percentage = (count / total_customers) * 100
    #     print(f"{industry:<6}: {count:>4} 个客户 ({percentage:>5.1f}%)")
    # print(f"\n总计: {total_customers} 个独立客户\n")
    
    # 使用新的编码器进行类别特征编码
    print("开始进行类别特征编码...")
    encoder = CategoricalEncoder()
    df_encoded = encoder.fit_transform(df_featured, target_col='Delay Date')
    
    # 保存编码器
    models_path = current_dir / "models"
    encoder.save(models_path / 'categorical_encoder.pkl')
    
    print("特征工程完成")
    # 找出新增的编码列
    original_cols = set(df_featured.columns)
    encoded_cols = set(df_encoded.columns)
    newly_encoded_cols = [col for col in encoded_cols if col.endswith('_encoded')]
    print("新增的编码特征:", newly_encoded_cols)
    
    # 保存特征工程后的数据
    output_path = current_dir / "data" / "processed" / "featured_data.csv"
    df_encoded.to_csv(output_path, index=False)
    print("特征工程后的数据已保存到:", output_path)
    
    return df_encoded

if __name__ == "__main__":
    main()
