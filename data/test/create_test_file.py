import pandas as pd

# 示例数据
data = {
    'Plant': ['6100', '6100', '6100'],
    'MRP': ['M31', 'M32', 'M33'],
    'Customer': [
        '阿特拉斯.科普柯(无锡)压缩机有限公司',
        '上海ABB电机有限公司',
        '西门子电机(中国)有限公司'
    ],
    'Type': ['特殊', '标准', '特殊'],
    'Material Description': [
        '电机 132kW 2P 315S/M WFF1',
        '电机 90kW 4P 280S/M WFF2',
        '电机 75kW 6P 250M/L WFF3'
    ],
    'Open': [1, 2, 1],
    'Plan Week': ['W52', 'W51', 'W50'],
    'Create date': ['2025-08-15', '2025-08-16', '2025-08-17']
}

# 创建DataFrame并保存为Excel
df = pd.DataFrame(data)
df.to_excel('test_orders.xlsx', index=False)
