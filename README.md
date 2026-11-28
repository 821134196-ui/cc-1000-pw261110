# 列式表达式求值器

一个小型但完整的列式（chunk 级）表达式求值实现，附带一个标量解释器作为
**可执行规格**。两者对同一批数据必须逐行、逐错误完全一致。

## 快速开始

```python
from columnar_expr import *

expr = if_(
    binop(">", to_int(col("a")), lit(0)),
    to_int(col("b")),
    to_int(col("c")),
)

rows = [
    {"a": "1",  "b": "2",   "c": "bad"},   # 走 then：c 的非法转换被遮住
    {"a": "-1", "b": "bad", "c": "3"},     # 走 else：b 的非法转换被遮住
]
assert evaluate_scalar(expr, rows) == [2, 3]

# 列式输入：每个 chunk 是列式字典，列顺序/列集合可以不同
chunks = [{"a": ["1", "-1"], "b": ["2", "bad"], "c": ["bad", "3"]}]
assert evaluate_columnar(expr, chunks) == [2, 3]
```

无需第三方依赖，Python 3.11+；测试用标准库 `unittest`：

```bash
python3 -m unittest discover -s tests -v
```

## 值域与错误

* 单元格取值：`int`、`str`、`None`（SQL 空值），或者一个 `Err`。
* **错误是数据，不是异常**：某一行的错误只写进该行的结果槽，绝不让整个批次
  失败。结构性问题（列长度不一致、`num_rows` 与列长度冲突）属于调用方 bug，
  会抛 `ValueError`。
* 错误类别（稳定字符串）：`invalid_cast`、`type_error`、
  `division_by_zero`、`missing_column`。
* 二元运算的错误优先级固定为**先左后右**，所以标量/列式/任意执行顺序对同
  一行报出的错误都一致。

## 转换语义（`CastInt`）

严格转换：可选正负号 + ASCII 数字，允许首尾 ASCII 空白。

| 输入 | 结果 |
| --- | --- |
| `"12"`、`"  -7  "` | `12`、`-7` |
| `None` | `None`（空值透传，不是错误） |
| `Err` | 原样上浮 |
| `"1.5"`、`""`、`"0x10"`、`"1_0"` | `invalid_cast` 错误 |
| `bool` | `invalid_cast`（布尔是独立类型，不隐式退化为 0/1） |

## 条件分支（`If`）

* 条件求值为 `Err` → 该行结果是该错误；**两个分支都不求值**。
* 条件为 `None` → 该行结果是 `None`（空值条件不选任何一支）。
* `int(0)` 走 else，非零走 then；`str` 条件 → 行级 `type_error`。
* **只有实际走到的分支会被求值**。列式引擎先算条件，再把选择集拆成
  then/else 两个位置桶，分别只对对应位置求值；未选中的分支对该行完全不被
  触碰，因此藏在其中的非法转换、除零或缺失列都不会产生影响。
  `test_untaken_branch_cast_is_never_invoked` 用 monkeypatch 统计了
  `cast_int_cell` 的实际调用，验证非法单元格根本没被读。

## 多批次 / 列布局

* 输入按 chunk 给出（列式、列优先）。不同 chunk 可以有不同列集合、不同列顺序、
  不同行数；结果按 chunk 顺序拼接。
* 空列集合的 chunk（`{}`，本身没有列也就没有行数信息）需通过
  `num_rows_per_chunk` 提供行数。
* 调整列布局（列顺序、增删无关列、切分 chunk、chunk 内行顺序）不改变结果；
  这一点由 `LayoutInvarianceTests` 覆盖，并含 200 组随机布局与标量基准比对。

## 错误行定位

`diagnostics` 模块给出**批次全局**行号：

```python
per_chunk = evaluate_chunks(expr, chunks)          # 每 chunk 一份结果
error_rows_per_chunk(per_chunk)                    # [[(全局行号, Err), ...], ...]
error_rows(cells, offset=0)                        # 单段结果 → [(行号, Err)]
first_error(cells, offset=0)                       # 最早的一个错误
```

## 模块结构

| 文件 | 职责 |
| --- | --- |
| `values.py` | `Value`/`Cell`/`Err` 值域与错误类别常量 |
| `nodes.py` | AST 节点与构造辅助函数 |
| `semantics.py` | **唯一的**逐行语义：转换、二元运算、条件判定 |
| `scalar.py` | 标量基准解释器（一次一行，递归树遍历） |
| `columnar.py` | 向量化求值器（选择集 + 分支遮罩） |
| `chunks.py` | 多 chunk 求值（保留每 chunk 结果） |
| `diagnostics.py` | 错误行定位 |
| `tests/test_evaluator.py` | 20 项测试：分支遮罩、错误定位、布局不变性、随机差分 |

## 设计要点

1. **语义单点**：两个引擎只共享 `semantics.py`，它们之间唯一的差别是*调度*
   （逐行 vs. 选择集），故不可能出现语义漂移。
2. **选择集（selection mask）**：`_eval(expr, chunk, sel)` 只在 `sel` 的位置
   上产出结果。分支遮罩由此自然得出，且嵌套分支可以继续收窄选择集。
3. **差分测试**：随机表达式生成器（400 组）+ 随机布局（200 组）都以标量引擎
   为基准断言完全相等，`Err` 用 frozen dataclass，等值比较覆盖 kind 与 message。
