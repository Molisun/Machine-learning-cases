from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import sys
import io
import logging
import time
from datetime import datetime
from typing import List, Dict
import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# 配置uvicorn的日志格式
import uvicorn.logging
for handler in logging.root.handlers:
    if isinstance(handler, uvicorn.logging.ColourizedFormatter):
        handler.use_colors = False
        handler.fmt = '%(asctime)s [%(levelname)s] %(message)s'
        handler.datefmt = '%Y-%m-%d %H:%M:%S'

# 将src目录添加到系统路径中
sys.path.append(str(Path(__file__).resolve().parent.parent))
from models.predict import DelayPredictorService

app = FastAPI(
    title="延误预测API",
    description="提供单条数据和批量数据的延误预测服务",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 添加请求处理中间件来记录请求信息
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    logging.info(
        f"请求方法: {request.method} | "
        f"路径: {request.url.path} | "
        f"处理时间: {process_time:.2f}ms | "
        f"状态码: {response.status_code}"
    )
    return response

# 定义输入数据模型
class OrderInput(BaseModel):
    Plant: str
    MRP: str
    Customer: str
    Type: str
    Material_Description: str
    Open: int
    Plan_Week: str
    Create_date: str

    def to_dict(self):
        return {
            'Plant': self.Plant,
            'MRP': self.MRP,
            'Customer': self.Customer,
            'Type': self.Type,
            'Material Description': self.Material_Description,
            'Open': self.Open,
            'Plan Week': self.Plan_Week,
            'Create date': self.Create_date
        }

# 定义输出数据模型
class PredictionOutput(BaseModel):
    predicted_delay: float
    risk_level: str

    @classmethod
    def from_prediction(cls, prediction: Dict):
        return cls(
            predicted_delay=float(prediction['predicted_delay']),
            risk_level=prediction['risk_level']
        )

# 初始化预测服务
model_dir = Path(__file__).resolve().parent.parent.parent / "models"
logging.info(f"正在加载模型及相关组件...")
predictor = DelayPredictorService(model_dir)
logging.info(f"模型及相关组件加载完成！")

@app.post("/predict/single", response_model=PredictionOutput)
async def predict_single(order: OrderInput):
    """
    预测单条订单数据的延误天数
    
    请求格式示例:
    ```json
    {
        "Plant": "6100",
        "MRP": "M31",
        "Customer": "阿特拉斯.科普柯(无锡)压缩机有限公司",
        "Type": "特殊",
        "Material_Description": "电机 132kW 2P 315S/M WFF1",
        "Open": 1,
        "Plan_Week": "W52",
        "Create_date": "2025-08-15"
    }
    ```
    
    注意：
    - Content-Type 必须设置为 application/json
    - 请求体必须是JSON格式
    """
    logging.info("收到单条预测请求")

    try:
        # 转换输入数据为字典格式
        input_data = order.to_dict()
        logging.info(f"预测输入数据: {' '.join([f'{k}={repr(v)}' for k, v in input_data.items()])}")

        logging.info(f"预测输入数据: {input_data}")
        
        # 准备特征
        features = predictor.prepare_features(input_data)
        
        # 进行预测
        result = predictor.predict(features)
        result['predicted_delay'] = float(result['predicted_delay'])  # 确保是Python float类型
        
        logging.info(f"预测结果: {result}")
        return PredictionOutput.from_prediction(result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/batch", response_model=List[PredictionOutput])
async def predict_batch(file: UploadFile = File(...)):
    """
    预测Excel文件中的多条订单数据的延误天数
    
    请求格式：
    - 使用 multipart/form-data
    - 参数名必须为 'file'
    - 文件必须是Excel格式 (.xlsx 或 .xls)
    
    Excel文件必须包含以下列：
    - Plant
    - MRP
    - Customer
    - Type
    - Material Description
    - Open
    - Plan Week
    - Create date
    """
    logging.info(f"收到批量预测请求，文件名: {file.filename}")
    if not file.filename.endswith(('.xlsx', '.xls')):
        raise HTTPException(
            status_code=400,
            detail="只支持Excel文件格式 (.xlsx 或 .xls)"
        )
    try:
        # 读取上传的Excel文件
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))
        
        required_columns = [
            'Plant', 'MRP', 'Customer', 'Type', 
            'Material Description', 'Open', 'Plan Week', 'Create date'
        ]
        
        # 检查是否包含所有必需的列
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Excel文件缺少以下必需列：{', '.join(missing_columns)}"
            )
        
        results = []
        # 对每一行数据进行预测
        total_rows = len(df)
        logging.info(f"开始处理Excel文件中的 {total_rows} 条数据")
        
        for index, row in df.iterrows():
            input_data = row[required_columns].to_dict()
            features = predictor.prepare_features(input_data)
            result = predictor.predict(features)
            result['predicted_delay'] = float(result['predicted_delay'])  # 确保是Python float类型
            results.append(PredictionOutput.from_prediction(result))
            
            if (index + 1) % 10 == 0:  # 每处理10条数据输出一次进度
                logging.info(f"已处理 {index + 1}/{total_rows} 条数据")
        
        logging.info("批量预测完成")
        logging.info(f"预测结果数量: {len(results)}")
        return results
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.config.LOGGING_CONFIG["formatters"]["default"]["fmt"] = "%(asctime)s [%(levelname)s] %(message)s"
    uvicorn.config.LOGGING_CONFIG["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    uvicorn.config.LOGGING_CONFIG["formatters"]["access"]["fmt"] = "%(asctime)s [%(levelname)s] %(message)s"
    uvicorn.config.LOGGING_CONFIG["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    uvicorn.run(app, host="0.0.0.0", port=8000)
