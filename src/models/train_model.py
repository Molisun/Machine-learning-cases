import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from typing import Tuple, Dict, Any
import joblib
from pathlib import Path
import sys

# 将src目录添加到系统路径中
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.encoder import CategoricalEncoder

class DelayPredictor:
    def __init__(self, model_type: str = 'xgboost'):
        """
        延误预测模型
        Args:
            model_type: 模型类型，可选 'xgboost' 或 'lightgbm'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.features_used = None
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备建模数据
        - 分离特征和目标变量
        - 只选择订单早期可用的特征
        """
        # 选择早期可用的特征
        self.features_used = [col for col in df.columns if col.endswith('_encoded') 
                        or col in ['功率_kW', '极数', 'Open', 
                                 'order_year', 'order_month', 'order_quarter', 'order_dayofweek']]
        
        X = df[self.features_used]
        y = df['Delay Date']
        
        return X, y

    def train(self, X: pd.DataFrame, y: pd.Series, use_hyperparameter_tuning: bool = True) -> Dict[str, Any]:
        """
        训练模型并返回交叉验证结果
        Args:
            X (pd.DataFrame): 特征数据
            y (pd.Series): 目标数据
            use_hyperparameter_tuning (bool): 是否进行超参数调优
        """
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # 初始化模型
        if self.model_type == 'xgboost':
            base_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        else:
            base_model = lgb.LGBMRegressor(objective='regression', random_state=42)

        if use_hyperparameter_tuning and self.model_type == 'xgboost':
            print("开始进行XGBoost超参数调优...")
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 7, 9],
                'learning_rate': [0.05, 0.1],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9]
            }
            
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=3,  # 使用3折交叉验证以加快速度
                scoring='neg_mean_squared_error',
                n_jobs=-1, # 使用所有可用CPU核心
                verbose=1
            )
            grid_search.fit(X_scaled, y)
            
            self.model = grid_search.best_estimator_
            print("\n最佳超参数:", grid_search.best_params_)
            
            # 使用最佳模型进行最终评估
            cv_score = np.sqrt(-grid_search.best_score_)
            print(f"通过GridSearch找到的最佳模型的交叉验证RMSE: {cv_score:.2f}")
            
            results = {
                'best_params': grid_search.best_params_,
                'best_cv_rmse': cv_score
            }

        else:
            print("使用默认参数进行模型训练...")
            # 使用默认或预设参数训练
            self.model = base_model
            self.model.fit(X_scaled, y)
            # 进行交叉验证
            cv_scores = cross_val_score(self.model, X_scaled, y, 
                                      cv=5, scoring='neg_mean_squared_error')
            rmse_scores = np.sqrt(-cv_scores)
            results = {
                'mean_rmse': rmse_scores.mean(),
                'std_rmse': rmse_scores.std(),
                'cv_scores': rmse_scores.tolist()
            }

        # 计算特征重要性
        if self.model_type == 'xgboost':
            importance = self.model.feature_importances_
        else:
            importance = self.model.feature_importances_
            
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """使用训练好的模型进行预测"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def save_model(self, model_dir: str):
        """保存模型、标准化器和使用的特征列表"""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存模型
        joblib.dump(self.model, model_dir / f'delay_predictor_{self.model_type}.pkl')
        # 保存标准化器
        joblib.dump(self.scaler, model_dir / 'scaler.pkl')
        # 保存使用的特征列表
        joblib.dump(self.features_used, model_dir / 'features_used.pkl')
        # 保存特征重要性
        if self.feature_importance is not None:
            self.feature_importance.to_csv(model_dir / 'feature_importance.csv', index=False)
    
    def load_model(self, model_dir: str):
        """加载已保存的模型、标准化器和特征列表"""
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / f'delay_predictor_{self.model_type}.pkl')
        self.scaler = joblib.load(model_dir / 'scaler.pkl')
        self.features_used = joblib.load(model_dir / 'features_used.pkl')
        if (model_dir / 'feature_importance.csv').exists():
            self.feature_importance = pd.read_csv(model_dir / 'feature_importance.csv')

def main():
    # 示例使用
    from data.data_preprocessing import DataPreprocessor
    from features.feature_engineering import FeatureEngineer
    
    # 数据预处理
    current_dir = Path(__file__).parent.parent.parent
    data_path = current_dir / "data" / "processed" / "data.csv"
    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.load_data()
    df = preprocessor.preprocess_data(df)
    
    # 特征工程
    engineer = FeatureEngineer()
    df_featured = engineer.add_motor_features(df)
    df_featured = engineer.add_time_features(df_featured)
    
    # 类别特征编码
    encoder = CategoricalEncoder()
    df_encoded = encoder.fit_transform(df_featured, target_col='Delay Date')
    
    # 保存编码器
    models_path = current_dir / "models"
    encoder.save(models_path / 'categorical_encoder.pkl')

    # 准备模型
    predictor = DelayPredictor(model_type='xgboost')
    X, y = predictor.prepare_data(df_encoded)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    
    # 训练模型（启用超参数调优）
    train_results = predictor.train(X_train, y_train, use_hyperparameter_tuning=True)
    
    # 在测试集上评估
    y_pred = predictor.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)
    
    print("\n优化后模型在测试集上的评估结果:")
    print(f"RMSE: {test_rmse:.2f}")
    print(f"MAE: {test_mae:.2f}")
    print(f"R2 Score: {test_r2:.3f}")
    
    # 查看特征重要性
    print("\n最重要的10个特征:")
    print(predictor.feature_importance.head(10))
    
    # 保存模型
    print (f"\n保存优化后的模型到: {models_path}")
    predictor.save_model(models_path)

if __name__ == "__main__":
    main()
