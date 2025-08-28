import pandas as pd
import numpy as np
from pathlib import Path

class DataPreprocessor:
    def __init__(self, data_path: str):
        """
        数据预处理类
        Args:
            data_path: CSV文件路径
        """
        self.data_path = Path(data_path)
        
    def load_data(self) -> pd.DataFrame:
        """加载CSV数据"""
        df = pd.read_csv(self.data_path)
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据预处理
        - 处理日期列
        - 处理缺失值
        - 数据类型转换
        """
        # 转换日期列
        df['Create date'] = pd.to_datetime(df['Create date'])
        
        # 识别数值列和类别列
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns
        
        # 处理数值列的缺失值（使用中位数填充）
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
            
        # 处理类别列的缺失值（使用众数填充）
        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
            
        return df

    def get_early_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        获取订单早期可用的特征
        """
        early_features = [
            'Plant',                    # 工厂
            'MRP',                      # 电机类型
            'Customer',                 # 客户
            'Type',                     # 类型
            'Material Description',     # 物料描述
            'Open',                     # 排产数量
            'Plan Week',               # 周数
            'Create date'              # 订单创建日期
        ]
        
        # 确保所有特征都在数据框中
        available_features = [col for col in early_features if col in df.columns]
        
        return df[available_features]

def main():
    # 示例使用
    current_dir = Path(__file__).parent.parent.parent
    data_path = current_dir / "data" / "processed" / "data.csv"
    preprocessor = DataPreprocessor(data_path)
    
    # 加载数据
    df = preprocessor.load_data()
    print("数据加载完成，形状:", df.shape)
    
    # 预处理数据
    df_processed = preprocessor.preprocess_data(df)
    print("数据预处理完成")
    
    # 获取早期特征
    df_early = preprocessor.get_early_features(df_processed)
    print("早期特征提取完成，特征列表:", df_early.columns.tolist())
    
    # 保存处理后的数据
    output_path = current_dir / "data" / "processed" / "process_data.csv"
    df_processed.to_csv(output_path, index=False)
    print("预处理后的数据已保存到:", output_path)
    
    return df_processed, df_early

if __name__ == "__main__":
    main()
