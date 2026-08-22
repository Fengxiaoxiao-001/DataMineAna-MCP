# 常用接口文档

> 20 个常用工具，覆盖大部分场景。如需更多功能，请求 `get_full_api`。

---

## 数据预处理

### load_data
加载数据文件（CSV/Excel/TSV/JSON/Parquet）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| path | str | 是 | 文件路径 |
| file_type | str | 否 | 文件类型（自动推断） |
| columns | list | 否 | 只加载指定列 |
| encoding | str | 否 | 编码格式 |
| lazy | bool | 否 | 大文件分块加载 |
| return_mode | str | 否 | 默认 summary |

**返回**: `{"success": true, "dataset_id": "...", "profile": {...}}`

---

### clean_data
数据清洗（缺失值/异常值/去重/类型转换一步到位）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| missing_strategy | str | 否 | mean/median/mode/constant/ffill/bfill/interpolate/drop_rows/drop_cols/knn/mice |
| missing_columns | list | 否 | 目标列 |
| drop_duplicates | bool | 否 | 去重，默认 true |
| handle_outliers | bool | 否 | 处理异常值，默认 false |
| outlier_method | str | 否 | iqr/zscore |
| outlier_action | str | 否 | cap/null/drop |
| convert_types | dict | 否 | {"col": "type"} |
| return_mode | str | 否 | 默认 summary |

---

### transform_data
数据变换。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| scale | str | 否 | minmax/standard/robust |
| scale_columns | list | 否 | 缩放目标列 |
| log_transform | bool | 否 | 对数变换 |
| one_hot | bool | 否 | 独热编码 |
| datetime_column | str | 否 | 日期特征提取列 |
| binning | dict | 否 | {"column": "col", "bins": 5} |
| return_mode | str | 否 | 默认 summary |

---

### split_data
数据划分。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| method | str | 否 | random/stratified/time/group/kfold |
| return_mode | str | 否 | 默认 summary |

**返回**: 每个 split 有独立 dataset_id

---

### get_profile
查看数据档案。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| return_mode | str | 否 | summary/full |

---

## 数据分析

### analyze_summary
数据摘要（描述性统计）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| columns | list | 否 | 指定列 |
| return_mode | str | 否 | 默认 summary |

---

### analyze_correlation
相关性分析。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| method | str | 否 | pearson/spearman/kendall |
| columns | list | 否 | 指定列 |
| return_mode | str | 否 | 默认 summary |

---

### analyze_distribution
分布分析。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| columns | list | 否 | 指定列 |
| return_mode | str | 否 | 默认 summary |

---

### hypothesis_test
假设检验。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| test_type | str | 是 | ttest_ind/ttest_onesample/ttest_paired/chi2/anova/normality/mannwhitney/wilcoxon/kruskalwallis/levene |
| return_mode | str | 否 | 默认 summary |

额外参数随 test_type 变化（column, group_column, col1, col2 等）。

---

## 可视化

### plot_distribution
数值列分布直方图 + KDE。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| columns | list | 否 | 指定列（默认全部数值列） |
| bins | int | 否 | 直方图分箱数，默认 30 |

**返回**: `{"success": true, "image_path": "cache/plotting/xxx.png", "metrics": {...}}`

---

### plot_box
箱线图（异常值可视化）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| columns | list | 否 | 指定列 |

---

### plot_correlation_heatmap
相关性热力图。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| columns | list | 否 | 指定列 |
| method | str | 否 | pearson/spearman/kendall |

---

### plot_scatter
散点图。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| x_col | str | 是 | X 轴列 |
| y_col | str | 是 | Y 轴列 |
| color_col | str | 否 | 颜色分组列 |

---

### plot_before_after
前后对比图（处理前后数据分布对比）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id_before | str | 是 | 处理前数据集 ID |
| dataset_id_after | str | 是 | 处理后数据集 ID |
| columns | list | 否 | 指定列 |

---

## 数学建模

### regression
回归建模。支持 15 种模型。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| target_column | str | 是 | 目标列 |
| model_type | str | 否 | 模型类型，默认 linear_regression |
| feature_columns | list | 否 | 特征列 |
| test_size | float | 否 | 默认 0.2 |
| return_mode | str | 否 | 默认 summary |

**返回 metrics**: r2, rmse, mae, mape

---

### classification
分类建模。支持 14 种模型。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| target_column | str | 是 | 目标列 |
| model_type | str | 否 | 默认 logistic_regression |
| feature_columns | list | 否 | 特征列 |
| test_size | float | 否 | 默认 0.2 |
| return_mode | str | 否 | 默认 summary |

**返回 metrics**: accuracy, precision, recall, f1, confusion_matrix

---

### clustering
聚类建模。支持 8 种模型。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| model_type | str | 否 | 默认 kmeans |
| n_clusters | int | 否 | 聚类数，默认 3 |
| columns | list | 否 | 聚类特征列 |
| return_mode | str | 否 | 默认 summary |

**返回 metrics**: n_clusters, silhouette_score

---

### evaluate_model
模型评估（交叉验证）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| dataset_id | str | 是 | 数据集 ID |
| target_column | str | 是 | 目标列 |
| model_type | str | 否 | 模型类型 |
| cv | int | 否 | 折数，默认 5 |
| scoring | str | 否 | 评估指标 |
| return_mode | str | 否 | 默认 summary |

**返回 metrics**: mean_score, std_score, scores

---

## 系统

### get_pipeline_report
获取完整调用流水线报告（用于写论文）。无参数。

**返回**: total_calls, success_count, fail_count, steps（每步详情）
