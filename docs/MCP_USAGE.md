# MCP 使用说明

## 概述

DataMineAna MCP 为大模型/Agent 提供数据预处理、数据分析、数学建模、数据可视化能力。所有操作基于 dataset_id 追踪，MCP 内部自动维护数据档案。

## 工作流程

各阶段无固定顺序，可自由组合（如 预处理→分析→预处理→建模→分析）：

```
load_data(path) -> dataset_id
    |
    v
+-- 预处理 -----------------+
| clean_data                 |
| transform_data             |
| split_data                 |
| execute_preprocessing      |
+----------------------------+
    |
    v
+-- 分析 -------------------+
| analyze_summary            |
| analyze_correlation        |
| analyze_distribution       |
| hypothesis_test            |
| execute_analysis           |
+----------------------------+
    |
    v
+-- 可视化 -----------------+
| plot_distribution          |
| plot_box                   |
| plot_scatter               |
| plot_correlation_heatmap   |
| plot_before_after          |
+----------------------------+
    |
    v
+-- 建模 -------------------+
| regression                 |
| classification             |
| clustering                 |
| evaluate_model             |
| grid_search                |
| execute_modeling           |
+----------------------------+
    |
    v
get_pipeline_report -> 完整调用步骤（用于写论文）
```

任何步骤的输出都可以作为另一模块的输入，无阶段限制。

## 核心概念

### dataset_id
加载数据后获得的唯一标识符，所有操作基于此 ID。

### return_mode（控制返回内容）
每个工具支持 return_mode 参数：
- `summary`（默认）：摘要信息
- `full`：完整信息含数据档案
- `data`：前 200 行数据
- `head`：前 5 行
- `tail`：后 5 行
- `sample`：随机 5 行
- `path`：文件路径

### 数据档案
每次操作自动更新数据集信息（形状、列、类型、缺失值、统计量）。用 `get_profile(dataset_id)` 查看。

### 可视化
所有绘图工具返回图片路径（`image_path`）和相关指标。图片保存在 `cache/plotting/`。

### 动态方法执行
通过 `execute_preprocessing` / `execute_analysis` / `execute_modeling` 可执行任意已注册方法，用 `method_name` 指定。

### 高级扩展
- `list_advanced_methods`：列出所有高级方法
- `create_method`：通过 Python 代码字符串动态创建新方法
- `get_method_schema`：获取任意方法的完整参数 Schema

### 数据集管理
- `list_datasets`：列出所有已加载数据集
- `delete_dataset`：删除指定数据集

## 文档体系

- **MCP_USAGE.md**（本文档）：使用说明
- **COMMON_API.md**：常用接口（初始传递）
- **FULL_API.md**：全部接口（按需传递，用 get_full_api 获取）

## 错误处理

所有工具返回 `{"success": true/false, ...}`。失败时包含 `error` 字段。

## 规则

1. 先 `load_data` 获取 dataset_id
2. `return_mode` 控制返回内容量
3. `get_pipeline_report` 获取完整调用步骤
4. 缓存自动管理，无需手动清理
5. 常用接口不够时，请求 `get_full_api` 获取完整文档
6. 各阶段无固定顺序，可自由组合
