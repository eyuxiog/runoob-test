# RefQ 季报指标查询函数

这个模块实现了 RefQ 函数，用于查询前移N个季度的财报指标，并支持空值补全。

## 功能特性

- 支持季度前移查询（shift_quarters）
- 三种空值处理策略（fill_option）
- 正确处理跨年季度计算
- 使用 Polars 进行高效数据操作
- 最多往前搜索4个季度进行空值补全

## 函数签名

```python
def RefQ(df: pl.DataFrame, column: str, shift_quarters: int = 0, fill_option: int = 0) -> pl.Series
```

## 参数说明

- `df`: Polars DataFrame，包含季度数据
- `column`: 要查询的指标列名
- `shift_quarters`: 前移的季度数，0表示最新季度
- `fill_option`: 空值补全选项
  - 0: 往前搜索非空值，最多4个季度（默认）
  - 1: 保留空值
  - 2: 空值转换为0

## 数据格式

- 输入：Polars DataFrame
- 季度列：名为 "quarter"，格式为 YYYYMMDD（季末日期）
- 数据按时间降序排列（最新季报在前）

## 季度格式

- Q1: 0331
- Q2: 0630
- Q3: 0930
- Q4: 1231

## 使用示例

```python
import polars as pl
from financial_indicators import RefQ

# 示例数据
df = pl.DataFrame({
    "quarter": [20160630, 20160331, 20151231, 20150930],
    "营业收入": [1000, None, 900, 850],
    "净利润": [200, 180, None, 150]
})

# 示例1：默认补全（最多往前找4个季度）
result = RefQ(df, "营业收入", shift_quarters=1, fill_option=0)
# 返回2016Q1的营业收入，由于为null，往前找到2015Q4的900

# 示例2：保留空值
result = RefQ(df, "营业收入", shift_quarters=1, fill_option=1)
# 返回2016Q1的营业收入null

# 示例3：空值转0
result = RefQ(df, "营业收入", shift_quarters=1, fill_option=2)
# 返回0
```

## 安装依赖

```bash
pip install polars
```

## 测试

运行测试文件验证功能：

```bash
python financial_indicators.py
```
