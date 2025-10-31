import polars as pl
from typing import Optional


def RefQ(df: pl.DataFrame, column: str, shift_quarters: int = 0, fill_option: int = 0) -> pl.Series:
    """
    查询前移N个季度的财报指标，并支持空值补全。
    
    Args:
        df: Polars DataFrame，包含季度数据
        column: 要查询的指标列名
        shift_quarters: 前移的季度数，0表示最新季度
        fill_option: 空值补全选项
                   0: 往前搜索非空值，最多4个季度
                   1: 保留空值
                   2: 空值转换为0
    
    Returns:
        pl.Series: 查询结果，与输入DataFrame行数相同
    """
    # 验证输入参数
    if shift_quarters < 0:
        raise ValueError("shift_quarters must be non-negative")
    if fill_option not in [0, 1, 2]:
        raise ValueError("fill_option must be 0, 1, or 2")
    
    # 获取DataFrame行数
    n_rows = df.height
    
    # 如果DataFrame为空，返回全空值的Series
    if n_rows == 0:
        return pl.Series([None] * n_rows)
    
    # 检查列是否存在
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")
    
    # 检查quarter列是否存在
    if "quarter" not in df.columns:
        raise ValueError("Column 'quarter' not found in DataFrame")
    
    # 获取季度列
    quarters = df["quarter"].to_list()
    
    # 创建结果Series
    result_values = []
    
    for i, current_quarter in enumerate(quarters):
        # 计算目标季度（从当前季度前移shift_quarters个季度）
        target_quarter = _shift_quarter_back(current_quarter, shift_quarters)
        
        # 查找目标季度的值
        value = _find_value_for_quarter(df, column, target_quarter, fill_option)
        result_values.append(value)
    
    return pl.Series(result_values)


def _shift_quarter_back(quarter: int, shift_quarters: int) -> int:
    """
    将季度前移指定数量的季度。
    
    Args:
        quarter: 当前季度，格式为YYYYMMDD
        shift_quarters: 要前移的季度数
    
    Returns:
        int: 前移后的季度，格式为YYYYMMDD
    """
    year = quarter // 10000
    month_day = quarter % 10000
    
    # 确定当前季度
    if month_day == 1231:  # Q4
        current_quarter = 4
    elif month_day == 930:  # Q3
        current_quarter = 3
    elif month_day == 630:  # Q2
        current_quarter = 2
    elif month_day == 331:  # Q1
        current_quarter = 1
    else:
        raise ValueError(f"Invalid quarter format: {quarter}")
    
    # 计算目标季度
    target_quarter_num = current_quarter - shift_quarters
    target_year = year
    
    # 处理跨年
    while target_quarter_num <= 0:
        target_year -= 1
        target_quarter_num += 4
    
    # 转换回YYYYMMDD格式
    if target_quarter_num == 1:
        return target_year * 10000 + 331
    elif target_quarter_num == 2:
        return target_year * 10000 + 630
    elif target_quarter_num == 3:
        return target_year * 10000 + 930
    elif target_quarter_num == 4:
        return target_year * 10000 + 1231
    else:
        raise ValueError(f"Invalid target quarter: {target_quarter_num}")


def _find_value_for_quarter(df: pl.DataFrame, column: str, target_quarter: int, fill_option: int) -> Optional[float]:
    """
    在DataFrame中查找指定季度的值，根据fill_option处理空值。
    
    Args:
        df: Polars DataFrame
        column: 要查询的列名
        target_quarter: 目标季度
        fill_option: 空值处理选项
    
    Returns:
        Optional[float]: 查找到的值
    """
    # 查找目标季度
    target_row = df.filter(df["quarter"] == target_quarter)
    
    if target_row.height > 0:
        value = target_row[column][0]
        
        # 如果值为空，根据fill_option处理
        if value is None:
            if fill_option == 0:
                # 往前搜索非空值，最多4个季度
                return _search_backward_for_value(df, column, target_quarter)
            elif fill_option == 1:
                # 保留空值
                return None
            elif fill_option == 2:
                # 空值转0
                return 0.0
        else:
            return value
    else:
        # 目标季度不存在，根据fill_option处理
        if fill_option == 0:
            # 往前搜索非空值，最多4个季度
            return _search_backward_for_value(df, column, target_quarter)
        elif fill_option == 1:
            # 保留空值
            return None
        elif fill_option == 2:
            # 空值转0
            return 0.0


def _search_backward_for_value(df: pl.DataFrame, column: str, start_quarter: int) -> Optional[float]:
    """
    从指定季度开始往前搜索非空值，最多搜索4个季度。
    
    Args:
        df: Polars DataFrame
        column: 要查询的列名
        start_quarter: 开始搜索的季度
    
    Returns:
        Optional[float]: 找到的非空值，如果没找到返回None
    """
    current_quarter = start_quarter
    
    for _ in range(4):  # 最多搜索4个季度
        # 往前移动一个季度
        current_quarter = _shift_quarter_back(current_quarter, 1)
        
        # 查找该季度
        row = df.filter(df["quarter"] == current_quarter)
        
        if row.height > 0:
            value = row[column][0]
            if value is not None:
                return value
    
    # 没找到非空值
    return None


# 测试函数
def _test_refq():
    """测试RefQ函数"""
    # 示例数据
    df = pl.DataFrame({
        "quarter": [20160630, 20160331, 20151231, 20150930, 20150630, 20150331],
        "营业收入": [1000, None, 900, 850, 800, None],
        "净利润": [200, 180, None, 150, 140, 130]
    })
    
    print("测试数据:")
    print(df)
    print()
    
    # 测试1：默认补全（最多往前找4个季度）
    print("测试1 - RefQ(df, '营业收入', shift_quarters=1, fill_option=0):")
    result1 = RefQ(df, "营业收入", shift_quarters=1, fill_option=0)
    print(result1)
    print("实际结果分析:")
    print("Row 0: 20160630 -> 20160331 -> 营业收入=null -> 往前找20151231=900")
    print("Row 1: 20160331 -> 20151231 -> 营业收入=900")
    print("Row 2: 20151231 -> 20150930 -> 营业收入=850")
    print("Row 3: 20150930 -> 20150630 -> 营业收入=800")
    print("Row 4: 20150630 -> 20150331 -> 营业收入=null -> 往前找但无数据")
    print("Row 5: 20150331 -> 20141231 -> 不存在 -> 往前找但无数据")
    print()
    
    # 测试2：保留空值
    print("测试2 - RefQ(df, '营业收入', shift_quarters=1, fill_option=1):")
    result2 = RefQ(df, "营业收入", shift_quarters=1, fill_option=1)
    print(result2)
    print("实际结果分析:")
    print("Row 0: 20160630 -> 20160331 -> 营业收入=null -> 保留null")
    print("Row 1: 20160331 -> 20151231 -> 营业收入=900")
    print("Row 2: 20151231 -> 20150930 -> 营业收入=850")
    print("Row 3: 20150930 -> 20150630 -> 营业收入=800")
    print("Row 4: 20150630 -> 20150331 -> 营业收入=null -> 保留null")
    print("Row 5: 20150331 -> 20141231 -> 不存在 -> 保留null")
    print()
    
    # 测试3：空值转0
    print("测试3 - RefQ(df, '营业收入', shift_quarters=1, fill_option=2):")
    result3 = RefQ(df, "营业收入", shift_quarters=1, fill_option=2)
    print(result3)
    print("实际结果分析:")
    print("Row 0: 20160630 -> 20160331 -> 营业收入=null -> 转0")
    print("Row 1: 20160331 -> 20151231 -> 营业收入=900")
    print("Row 2: 20151231 -> 20150930 -> 营业收入=850")
    print("Row 3: 20150930 -> 20150630 -> 营业收入=800")
    print("Row 4: 20150630 -> 20150331 -> 营业收入=null -> 转0")
    print("Row 5: 20150331 -> 20141231 -> 不存在 -> 转0")
    print()
    
    # 测试4：shift_quarters=0（最新季度）
    print("测试4 - RefQ(df, '营业收入', shift_quarters=0, fill_option=0):")
    result4 = RefQ(df, "营业收入", shift_quarters=0, fill_option=0)
    print(result4)
    print("实际结果分析:")
    print("Row 0: 20160630 -> 20160630 -> 营业收入=1000")
    print("Row 1: 20160331 -> 20160331 -> 营业收入=null -> 往前找20151231=900")
    print("Row 2: 20151231 -> 20151231 -> 营业收入=900")
    print("Row 3: 20150930 -> 20150930 -> 营业收入=850")
    print("Row 4: 20150630 -> 20150630 -> 营业收入=800")
    print("Row 5: 20150331 -> 20150331 -> 营业收入=null -> 往前找但无数据")
    print()
    
    # 测试5：跨年测试
    print("测试5 - RefQ(df, '净利润', shift_quarters=2, fill_option=0):")
    result5 = RefQ(df, "净利润", shift_quarters=2, fill_option=0)
    print(result5)
    print("实际结果分析:")
    print("Row 0: 20160630 -> 20151231 -> 净利润=null -> 往前找20150930=150")
    print("Row 1: 20160331 -> 20150930 -> 净利润=150")
    print("Row 2: 20151231 -> 20150630 -> 净利润=140")
    print("Row 3: 20150930 -> 20150331 -> 净利润=130")
    print("Row 4: 20150630 -> 20141231 -> 不存在 -> 往前找但无数据")
    print("Row 5: 20150331 -> 20140930 -> 不存在 -> 往前找但无数据")
    print()


if __name__ == "__main__":
    _test_refq()
