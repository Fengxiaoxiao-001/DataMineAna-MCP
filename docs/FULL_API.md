# 全量接口文档

> 包含所有 37 个可用工具和 114 个方法的完整文档。当常用接口不够时请求此文档。

---

## 工具总览 (37 个)

| 模块 | 工具数 | 说明 |
|------|--------|------|
| preprocessing | 9 | 数据预处理 |
| analysis | 6 | 数据分析 |
| modeling | 8 | 数学建模 |
| plotting | 6 | 数据可视化 |
| advanced | 2 | 高级扩展 |
| system | 6 | 系统工具 |

---

## 数据预处理模块 (preprocessing) — 38 个方法

### 常用工具

| 工具 | 说明 |
|------|------|
| load_data | 加载数据文件 |
| clean_data | 数据清洗（一步到位） |
| transform_data | 数据变换 |
| split_data | 数据划分 |
| get_profile | 查看数据档案 |
| execute_preprocessing | 执行任意预处理方法（通过 method_name 指定） |
| list_preprocessing_methods | 列出所有预处理方法 |
| list_datasets | 列出已加载数据集 |
| delete_dataset | 删除数据集 |

### 清洗类方法 (cleaning) — 12 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| handle_missing | 缺失值处理 | strategy(mean/median/mode/constant/ffill/bfill/interpolate/drop_rows/drop_cols/knn/mice), columns, fill_value, threshold, n_neighbors |
| handle_outliers | 异常值处理 | method(iqr/zscore), action(cap/null/drop), columns |
| drop_duplicates | 去重 | subset |
| normalize_text | 文本规整 | columns, lower, strip, remove_special |
| convert_types | 类型转换 | type_map({"col": "int/float/str/category/datetime"}) |
| correct_values | 值校正 | corrections({"col": {old: new}}) |
| validate_values | 值验证 | rules({"col": {"min": x, "max": y}}) |
| handle_imbalanced | 不平衡处理 | strategy(oversample/undersample/smote), target_column |
| remove_constant_columns | 删除常量列 | threshold |
| remove_high_cardinality | 删除高基数列 | max_unique |
| encode_categorical | 分类编码 | method(label/onehot/target/frequency), columns |
| standardize_formats | 格式标准化 | columns, date_format |

### 变换类方法 (transformation) — 12 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| scale | 数据缩放 | method(minmax/standard/robust), columns |
| log_transform | 对数变换 | columns, offset |
| power_transform | 幂变换 | method(boxcox/yeo-johnson), columns |
| binning | 分箱 | column, bins, method(equal_width/equal_freq/kmeans) |
| one_hot_encode | 独热编码 | columns, drop_first |
| label_encode | 标签编码 | columns |
| target_encode | 目标编码 | columns, target_column, smoothing |
| datetime_features | 日期特征 | column, features(year/month/day/hour/weekday/...) |
| polynomial_features | 多项式特征 | columns, degree |
| interaction_features | 交互特征 | columns, operations(mul/div/add/sub) |
| text_features | 文本特征 | column, method(count/tfidf) |
| custom_transform | 自定义变换 | column, expression |

### 规约类方法 (reduction) — 9 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| select_features | 特征筛选 | method(missing_rate/variance/correlation/chi2/f_classif), threshold, columns, target_column |
| pca | PCA 降维 | n_components, columns |
| tsne | t-SNE 降维 | n_components, perplexity, columns |
| lda | LDA 降维 | n_components, target_column |
| sample | 采样 | n, frac, stratify, random_state |
| optimize_memory | 内存优化 | - |
| remove_collinear | 删除共线列 | threshold |
| feature_importance_select | 重要性筛选 | target_column, n_features |
| variance_inflation_factor | VIF 分析 | columns, threshold |

### 拆分类方法 (splitting) — 5 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| random_split | 随机拆分 | train_ratio, valid_ratio, test_ratio, random_state |
| stratified_split | 分层拆分 | target_column, train_ratio, valid_ratio |
| time_split | 时间拆分 | time_column, train_ratio, valid_ratio |
| group_split | 分组拆分 | group_column, train_ratio, valid_ratio |
| kfold_split | K 折拆分 | n_splits, shuffle, target_column |

---

## 数据分析模块 (analysis) — 29 个方法

### 常用工具

| 工具 | 说明 |
|------|------|
| analyze_summary | 数据摘要 |
| analyze_correlation | 相关性分析 |
| analyze_distribution | 分布分析 |
| hypothesis_test | 假设检验 |
| execute_analysis | 执行任意分析方法 |
| list_analysis_methods | 列出所有分析方法 |

### 描述性分析 (descriptive) — 12 个

| method_name | 说明 |
|-------------|------|
| basic_stats | 基本统计量 |
| detailed_numeric_stats | 详细数值统计 |
| distribution | 分布分析（偏度/峰度/直方图） |
| frequency | 频率分析 |
| value_counts_all | 所有列值计数 |
| missing_analysis | 缺失值分析 |
| duplicate_analysis | 重复值分析 |
| outlier_detection | 异常值检测 |
| data_type_summary | 数据类型汇总 |
| unique_analysis | 唯一值分析 |
| percentiles | 百分位数 |
| group_stats | 分组统计 |

### 推断性分析 (inferential) — 11 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| ttest_onesample | 单样本 t 检验 | column, popmean |
| ttest_ind | 独立样本 t 检验 | col1, col2 |
| ttest_paired | 配对样本 t 检验 | col1, col2 |
| chi2_test | 卡方检验 | col1, col2 |
| anova | 方差分析 | column, group_column |
| mannwhitney | Mann-Whitney U 检验 | col1, col2 |
| wilcoxon | Wilcoxon 检验 | col1, col2 |
| kruskalwallis | Kruskal-Wallis 检验 | column, group_column |
| normality_test | 正态性检验 | column, method(shapiro/kstest) |
| levene_test | Levene 方差齐性检验 | column, group_column |
| correlation_test | 相关性检验 | col1, col2, method(pearson/spearman/kendall) |

### 相关性分析 (correlation) — 6 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| correlation_matrix | 相关矩阵 | method, columns |
| pairwise_correlation | 两两相关 | col1, col2, method |
| target_correlation | 与目标列相关 | target_column, method |
| partial_correlation | 偏相关 | x, y, covariates |
| correlation_network | 相关网络 | threshold, method |
| autocorrelation | 自相关 | column, max_lag |

---

## 数学建模模块 (modeling) — 47 个方法

### 常用工具

| 工具 | 说明 |
|------|------|
| regression | 回归建模 |
| classification | 分类建模 |
| clustering | 聚类建模 |
| evaluate_model | 模型评估 |
| grid_search | 网格搜索 |
| execute_modeling | 执行任意建模方法 |
| list_modeling_methods | 列出所有建模方法 |
| list_models | 列出所有模型类型 |

### 回归模型 (regression) — 15 个

| method_name | 说明 | 额外参数 |
|-------------|------|----------|
| linear_regression | 线性回归 | - |
| ridge_regression | 岭回归 | alpha |
| lasso_regression | Lasso 回归 | alpha |
| elastic_net | 弹性网络 | alpha, l1_ratio |
| bayesian_ridge | 贝叶斯岭回归 | - |
| huber_regression | Huber 回归 | epsilon |
| quantile_regression | 分位数回归 | quantile |
| svr | 支持向量回归 | kernel, C |
| decision_tree_regression | 决策树回归 | max_depth |
| random_forest_regression | 随机森林回归 | n_estimators, max_depth |
| gradient_boosting_regression | 梯度提升回归 | n_estimators, learning_rate, max_depth |
| xgboost_regression | XGBoost 回归 | n_estimators, learning_rate, max_depth |
| lightgbm_regression | LightGBM 回归 | n_estimators, learning_rate, max_depth |
| knn_regression | KNN 回归 | n_neighbors, weights |
| mlp_regression | 神经网络回归 | hidden_layers, max_iter |

### 分类模型 (classification) — 14 个

| method_name | 说明 | 额外参数 |
|-------------|------|----------|
| logistic_regression | 逻辑回归 | max_iter |
| lda_classifier | LDA 分类 | - |
| qda_classifier | QDA 分类 | - |
| svm_classifier | SVM 分类 | kernel, C |
| decision_tree_classifier | 决策树分类 | max_depth |
| random_forest_classifier | 随机森林分类 | n_estimators, max_depth |
| gradient_boosting_classifier | 梯度提升分类 | n_estimators, learning_rate, max_depth |
| xgboost_classifier | XGBoost 分类 | n_estimators, learning_rate, max_depth |
| lightgbm_classifier | LightGBM 分类 | n_estimators, learning_rate, max_depth |
| adaboost_classifier | AdaBoost 分类 | n_estimators |
| bagging_classifier | Bagging 分类 | n_estimators |
| knn_classifier | KNN 分类 | n_neighbors, weights |
| naive_bayes | 朴素贝叶斯 | method(gaussian/multinomial/bernoulli) |
| mlp_classifier | 神经网络分类 | hidden_layers, max_iter |

### 聚类模型 (clustering) — 8 个

| method_name | 说明 | 额外参数 |
|-------------|------|----------|
| kmeans | K-Means | n_clusters, n_init, max_iter |
| mini_batch_kmeans | Mini-Batch K-Means | n_clusters, batch_size |
| dbscan | DBSCAN | eps, min_samples |
| hierarchical | 层次聚类 | n_clusters, linkage |
| gaussian_mixture | 高斯混合 | n_components, covariance_type |
| spectral | 谱聚类 | n_clusters, affinity |
| birch | BIRCH | n_clusters, threshold |
| optics | OPTICS | min_samples, xi |

### 评估方法 (evaluation) — 10 个

| method_name | 说明 | 关键参数 |
|-------------|------|----------|
| cross_validate | 交叉验证 | model_type, target_column, cv, scoring |
| grid_search | 网格搜索 | model_type, target_column, param_grid, cv, scoring |
| random_search | 随机搜索 | model_type, target_column, param_distributions, n_iter, cv |
| learning_curve | 学习曲线 | model_type, target_column, cv |
| validation_curve | 验证曲线 | model_type, target_column, param_name, param_range, cv |
| roc_curve | ROC 曲线 | model_type, target_column |
| precision_recall_curve | PR 曲线 | model_type, target_column |
| feature_importance | 特征重要性 | model_type, target_column |
| permutation_importance | 排列重要性 | model_type, target_column, n_repeats |
| shap_values | SHAP 值分析 | model_type, target_column, max_samples |

---

## 可视化模块 (plotting) — 6 个工具

所有绘图工具返回 `{"success": true, "image_path": "cache/plotting/xxx.png", "metrics": {...}}`

| 工具 | 说明 | 关键参数 |
|------|------|----------|
| plot_distribution | 分布直方图 + KDE | dataset_id, columns, bins |
| plot_box | 箱线图 | dataset_id, columns |
| plot_correlation_heatmap | 相关性热力图 | dataset_id, columns, method |
| plot_scatter | 散点图 | dataset_id, x_col, y_col, color_col |
| plot_feature_importance | 特征重要性条形图 | feature_names, importance_values, top_n |
| plot_before_after | 前后对比图 | dataset_id_before, dataset_id_after, columns |

### 内部支持的绘图方法（通过 PlottingInterface 直接调用）

| 方法 | 说明 |
|------|------|
| distribution_plot | 分布直方图 + KDE |
| box_plot | 箱线图 |
| scatter_plot | 散点图 |
| correlation_heatmap | 相关性热力图 |
| confusion_matrix_plot | 混淆矩阵 |
| roc_curve_plot | ROC 曲线 |
| feature_importance_plot | 特征重要性 |
| residual_plot | 残差图 |
| pair_plot | 配对图 |
| before_after_comparison | 前后对比 |

---

## 高级扩展模块 (advanced) — 2 个工具

| 工具 | 说明 | 关键参数 |
|------|------|----------|
| list_advanced_methods | 列出所有高级扩展方法 | - |
| create_method | 动态创建新方法（通过 Python 代码字符串） | code, module |

### 动态创建方法示例

```python
code = '''
class MyMethod(BaseMethod):
    @property
    def name(self): return "my_method"
    @property
    def description(self): return "My custom method"
    @property
    def category(self): return "custom"

    def execute(self, df, **kwargs):
        # your logic here
        return MethodResult(df=df, success=True, message="done")
'''
server.call_tool("create_method", code=code, module="preprocessing")
```

---

## 系统工具 (system) — 6 个

| 工具 | 说明 | 关键参数 |
|------|------|----------|
| get_method_schema | 获取方法完整 Schema | method_name, module |
| get_call_records | 获取调用追踪记录 | limit |
| get_pipeline_report | 获取完整调用流水线报告 | - |
| cleanup_cache | 清理过期缓存 | max_age_hours |
| clear_cache | 清空所有缓存 | - |
| cache_stats | 缓存统计信息 | - |

