import pandas as pd
from sklearn.preprocessing import LabelEncoder
from category_encoders import TargetEncoder
import joblib
from pathlib import Path
from typing import List, Dict, Union
import numpy as np

class CategoricalEncoder:
    """
    处理类别特征的编码器。
    - 对高基数特征使用目标编码。
    - 对低基数特征使用标签编码。
    - 对客户名称进行行业分类处理。
    """
    # 客户行业关键词定义
    INDUSTRY_KEYWORDS = {
        '传动': ['传动', '泵', '液压', '气体', '流体'],
        '自动化': ['自动化'],
        '贸易': ['贸易', '工贸', '销售', '投资', '电机'],
        '建筑': ['建筑', '工程', '建设'],
        '工业': ['重工', '工业'],  
        '科技': ['智能', '科技', '研发'],  
        '纸业': ['纸'],
        '机械制造': ['机械', '制造'],
        '电气设备': ['机电','电气', '设备'],
        '装备': ['装备','风机','压缩机','冷却','散热','换热'],
        '其他': []  # 默认分类
    }
    
    @classmethod
    def identify_customer_industry(cls, customer_name: str) -> str:
        """
        根据客户名称识别行业
        
        Args:
            customer_name (str): 客户名称
            
        Returns:
            str: 识别出的行业类别
        """
        for industry, keywords in cls.INDUSTRY_KEYWORDS.items():
            if any(keyword in customer_name for keyword in keywords):
                return industry
        return '其他'
    def __init__(self, categorical_cols: List[str] = None, high_cardinality_threshold: int = 10):
        """
        Args:
            categorical_cols (List[str], optional): 需要编码的类别列列表。如果为None，将使用默认列表。
            high_cardinality_threshold (int, optional): 定义高基数特征的阈值。默认为 10。
        """
        self.categorical_cols = categorical_cols
        self.high_cardinality_threshold = high_cardinality_threshold
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.target_encoders: Dict[str, TargetEncoder] = {}
        self._fitted = False

    def fit(self, df: pd.DataFrame, target_col: str = None):
        """
        根据训练数据训练编码器。

        Args:
            df (pd.DataFrame): 训练数据。
            target_col (str, optional): 目标编码所需的目标变量列名。
        """
        if self.categorical_cols is None:
            self.categorical_cols = ['MRP', 'Type', '产品类别', '电机型号', '是否铝制', 'customer_industry']
        
        for col in self.categorical_cols:
            if col not in df.columns:
                continue
            
            # 确保列是字符串类型以进行一致处理
            series = df[col].fillna('MISSING').astype(str)
            n_unique = series.nunique()
            
            if n_unique > self.high_cardinality_threshold and target_col:
                # 训练目标编码器
                encoder = TargetEncoder()
                encoder.fit(series, df[target_col])
                self.target_encoders[col] = encoder
            else:
                # 训练标签编码器
                encoder = LabelEncoder()
                encoder.fit(series)
                self.label_encoders[col] = encoder
        
        self._fitted = True

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        使用训练好的编码器转换数据。

        Args:
            df (pd.DataFrame): 需要转换的数据。

        Returns:
            pd.DataFrame: 包含编码后特征的新DataFrame。
        """
        if not self._fitted:
            raise RuntimeError("编码器尚未训练，请先调用 'fit' 方法。")

        df_encoded = df.copy()
        
        # 如果存在Customer列，添加行业分类
        if 'Customer' in df.columns:
            df_encoded['customer_industry'] = df['Customer'].fillna('未知').apply(self.identify_customer_industry)
            
        # 应用目标编码
        for col, encoder in self.target_encoders.items():
            series = df[col].fillna('MISSING').astype(str)
            df_encoded[f'{col}_encoded'] = encoder.transform(series)
            
        # 应用标签编码
        for col, encoder in self.label_encoders.items():
            series = df[col].fillna('MISSING').astype(str)
            
            # 处理在训练集中未见过的值
            unseen_mask = ~series.isin(encoder.classes_)
            if unseen_mask.any():
                # 将未见过的值替换为一个特殊的“unseen”标签
                # 注意：标签编码器本身不支持增量学习，这里我们将其映射为-1或一个特定数字
                # 一个更稳健的方法是在fit时就包含一个'unseen'类别，但这里我们用一个简单方法
                encoded_series = pd.Series(-1, index=series.index) # 默认为-1（代表unseen）
                seen_mask = ~unseen_mask
                encoded_series[seen_mask] = encoder.transform(series[seen_mask])
                df_encoded[f'{col}_encoded'] = encoded_series
            else:
                df_encoded[f'{col}_encoded'] = encoder.transform(series)
                
        return df_encoded

    def fit_transform(self, df: pd.DataFrame, target_col: str = None) -> pd.DataFrame:
        """
        训练并转换数据。

        Args:
            df (pd.DataFrame): 训练数据。
            target_col (str, optional): 目标编码所需的目标变量列名。

        Returns:
            pd.DataFrame: 包含编码后特征的新DataFrame。
        """
        self.fit(df, target_col)
        return self.transform(df)

    def save(self, file_path: Union[str, Path]):
        """
        将训练好的编码器保存到文件。

        Args:
            file_path (Union[str, Path]): 保存路径。
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, file_path)
        print(f"编码器已保存到: {file_path}")

    @staticmethod
    def load(file_path: Union[str, Path]):
        """
        从文件加载编码器。

        Args:
            file_path (Union[str, Path]): 加载路径。

        Returns:
            CategoricalEncoder: 加载的编码器实例。
        """
        print(f"从 {file_path} 加载编码器。")
        return joblib.load(file_path)
