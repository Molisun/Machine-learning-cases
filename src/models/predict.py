import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from typing import List, Dict
import sys

# 将src目录添加到系统路径中
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.encoder import CategoricalEncoder
from features.feature_engineering import FeatureEngineer

class DelayPredictorService:
    def __init__(self, model_dir: str, model_type: str = 'xgboost'):
        """
        延误预测服务类
        Args:
            model_dir: 模型文件所在目录
            model_type: 模型类型 ('xgboost' 或 'lightgbm')
        """
        self.model_dir = Path(model_dir)
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.encoder: CategoricalEncoder = None
        self.feature_engineer = FeatureEngineer()
        self.features_used = None
        self.load_model()
        
    def load_model(self):
        """加载模型、标准化器、编码器和特征列表"""
        try:
            # 确保路径是Path对象
            self.model_dir = Path(self.model_dir)
            if not self.model_dir.exists():
                raise FileNotFoundError(f"模型目录不存在: {self.model_dir}")

            # 加载模型
            model_path = self.model_dir / f'delay_predictor_{self.model_type}.pkl'
            if not model_path.exists():
                raise FileNotFoundError(f"模型文件不存在: {model_path}")
            self.model = joblib.load(str(model_path))
            
            # 加载标准化器
            scaler_path = self.model_dir / 'scaler.pkl'
            if not scaler_path.exists():
                raise FileNotFoundError(f"标准化器文件不存在: {scaler_path}")
            self.scaler = joblib.load(str(scaler_path))
            
            # 加载编码器
            encoder_path = self.model_dir / 'categorical_encoder.pkl'
            if not encoder_path.exists():
                raise FileNotFoundError(f"编码器文件不存在: {encoder_path}")
            self.encoder = CategoricalEncoder.load(str(encoder_path))

            # 加载使用的特征列表
            features_used_path = self.model_dir / 'features_used.pkl'
            if not features_used_path.exists():
                raise FileNotFoundError(f"特征列表文件不存在: {features_used_path}")
            self.features_used = joblib.load(str(features_used_path))
                
            print("模型及相关组件加载成功！")
        except Exception as e:
            print(f"模型加载失败: {str(e)}")
            raise
    
    def prepare_features(self, input_data: Dict) -> pd.DataFrame:
        """
        准备模型输入特征
        Args:
            input_data: 包含原始订单信息的字典
        Returns:
            处理后的特征DataFrame
        """
        # 创建一行数据
        df = pd.DataFrame([input_data])
        
        # 1. 应用与训练时相同的特征工程流程
        #    - 处理日期
        df['Create date'] = pd.to_datetime(df['Create date'])
        #    - 添加时间特征
        df = self.feature_engineer.add_time_features(df)
        #    - 添加电机相关特征
        df = self.feature_engineer.add_motor_features(df)

        # 2. 应用已训练的编码器
        df_encoded = self.encoder.transform(df)
        
        # 3. 确保所有模型需要的特征都存在，并按正确的顺序排列
        missing_features = [feat for feat in self.features_used if feat not in df_encoded.columns]
        if missing_features:
            raise ValueError(f"经过特征工程和编码后，仍然缺少必要的特征: {missing_features}")
        
        return df_encoded[self.features_used]
    
    def predict(self, features: pd.DataFrame) -> Dict:
        """
        预测延误天数
        Args:
            features: 准备好的特征DataFrame
        Returns:
            预测结果字典
        """
        # 标准化特征
        X_scaled = self.scaler.transform(features)
        
        # 预测
        prediction = self.model.predict(X_scaled)[0]
        
        # 返回预测结果
        return {
            'predicted_delay': round(prediction, 1),
            'risk_level': self._get_risk_level(prediction)
        }
    
    def _get_risk_level(self, delay_days: float) -> str:
        """根据预测的延误天数判断风险等级"""
        if delay_days <= 5:
            return "低风险"
        elif delay_days <= 15:
            return "中风险"
        else:
            return "高风险"

def main():
    # 示例使用
    current_dir = Path(__file__).parent.parent.parent
    model_dir = current_dir / "models"
    
    try:
        predictor = DelayPredictorService(model_dir)
    except Exception as e:
        print(f"无法初始化预测服务，请确保已先运行 train_model.py 来训练和保存模型。错误: {e}")
        return

    # 示例输入数据（原始特征，非编码特征）
    sample_order = {
        'Plant': '6100',
        'MRP': 'M31',
        'Customer': '阿特拉斯.科普柯(无锡)压缩机有限公司',
        'Type': '特殊',
        'Material Description': '电机 132kW 2P 315S/M WFF1',
        'Open': 1,
        'Plan Week': 'W52',
        'Create date': '2025-08-15'
    }
    
    # 准备特征
    try:
        features = predictor.prepare_features(sample_order)
        
        # 进行预测
        result = predictor.predict(features)
        
        print("\n输入订单信息:")
        print(sample_order)
        print("\n预测结果:")
        print(f"预计延误天数: {result['predicted_delay']} 天")
        print(f"风险等级: {result['risk_level']}")

    except ValueError as e:
        print(f"\n特征准备失败: {e}")
    except Exception as e:
        print(f"\n预测过程中发生未知错误: {e}")


if __name__ == "__main__":
    main()
