"""核心绘图引擎——基于 matplotlib 的可视化绘图类。

所有绘图方法返回统一格式的字典：
{
    "success": True/False,
    "message": "...",
    "image_path": "cache/plotting/xxx.png",
    "metrics": {}
}
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

# Redirect matplotlib cache to project cache dir (avoid permission issues)
_MPL_CACHE = Path(__file__).resolve().parents[2] / "cache" / "plotting" / ".mpl_cache"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPL_CACHE)
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---------- 尝试导入 seaborn ----------
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    sns = None  # type: ignore
    HAS_SEABORN = False

# ---------- 中文字体设置 ----------
_FONT_CANDIDATES = ["SimHei", "Microsoft YaHei", "Microsoft YaHei UI",
                     "WenQuanYi Micro Hei", "Noto Sans CJK SC", "Arial Unicode MS"]
_FONT_SET = False


def _setup_chinese_font() -> None:
    """尝试设置中文字体，避免每次调用重复设置。"""
    global _FONT_SET
    if _FONT_SET:
        return
    available_names = {f.name for f in fm.fontManager.ttflist}
    for name in _FONT_CANDIDATES:
        if name in available_names:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            _FONT_SET = True
            return
    # 回退：使用默认字体，但仍关闭负号问题
    plt.rcParams["axes.unicode_minus"] = False
    _FONT_SET = True


# 默认绘图缓存目录
_DEFAULT_CACHE_DIR = "cache/plotting"


class Plotter:
    """核心绘图引擎。"""

    def __init__(self, cache_dir: str = _DEFAULT_CACHE_DIR) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        _setup_chinese_font()

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _save_fig(self, fig: plt.Figure, name: str) -> str:
        """保存 figure 到 cache 目录，返回路径字符串。"""
        filename = f"{name}_{uuid.uuid4().hex[:8]}.png"
        path = self._cache_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return str(path)

    @staticmethod
    def _success(path: str, message: str, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {"success": True, "message": message, "image_path": path}
        if metrics:
            result["metrics"] = metrics
        return result

    @staticmethod
    def _fail(message: str) -> Dict[str, Any]:
        return {"success": False, "message": message}

    def _get_numeric_columns(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[str]:
        """返回指定列中的数值列。"""
        if columns is not None:
            cols = [c for c in columns if c in df.columns]
        else:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return cols

    # ------------------------------------------------------------------
    # 1. 分布直方图 + KDE
    # ------------------------------------------------------------------
    def distribution_plot(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None,
        bins: int = 30, figsize: Tuple[int, int] = (12, 8),
    ) -> Dict[str, Any]:
        """直方图 + KDE 曲线，展示数值列的分布。"""
        try:
            cols = self._get_numeric_columns(df, columns)
            if not cols:
                return self._fail("没有可用的数值列进行分布绘图")

            n = len(cols)
            ncols = min(3, n)
            nrows = (n + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
            if n == 1:
                axes = np.array([axes])
            axes_flat = np.array(axes).flatten() if hasattr(axes, "flatten") else [axes]

            for i, col in enumerate(cols):
                ax = axes_flat[i]
                data = df[col].dropna()
                ax.hist(data, bins=bins, density=True, alpha=0.6, color="steelblue", edgecolor="white")
                # KDE
                try:
                    if HAS_SEABORN:
                        sns.kdeplot(data=data, ax=ax, color="darkred", linewidth=1.5)
                    else:
                        from scipy.stats import gaussian_kde
                        kde = gaussian_kde(data)
                        x_range = np.linspace(data.min(), data.max(), 200)
                        ax.plot(x_range, kde(x_range), color="darkred", linewidth=1.5)
                except Exception:
                    pass  # scipy 不可用则跳过 KDE
                ax.set_title(col, fontsize=11)
                ax.set_ylabel("密度")

            # 隐藏多余子图
            for j in range(n, len(axes_flat)):
                axes_flat[j].set_visible(False)

            fig.suptitle("分布直方图 + KDE", fontsize=14, y=1.02)
            fig.tight_layout()
            path = self._save_fig(fig, "distribution")
            return self._success(path, f"成功绘制 {n} 个数值列的分布图", {"columns": cols, "count": n})
        except Exception as e:
            return self._fail(f"绘制分布图出错: {e}")

    # ------------------------------------------------------------------
    # 2. 箱线图
    # ------------------------------------------------------------------
    def box_plot(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 6),
    ) -> Dict[str, Any]:
        """箱线图，展示数值列的分布和异常值。"""
        try:
            cols = self._get_numeric_columns(df, columns)
            if not cols:
                return self._fail("没有可用的数值列绘制箱线图")

            fig, ax = plt.subplots(figsize=figsize)
            data_to_plot = [df[c].dropna().values for c in cols]
            bp = ax.boxplot(data_to_plot, tick_labels=cols, patch_artist=True,
                            boxprops=dict(facecolor="lightblue", alpha=0.7))
            # 不同颜色
            colors = plt.cm.Set3(np.linspace(0, 1, len(cols)))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
            ax.set_title("箱线图", fontsize=14)
            ax.set_ylabel("数值")
            plt.xticks(rotation=45, ha="right")
            fig.tight_layout()
            path = self._save_fig(fig, "boxplot")

            metrics = {}
            for c in cols:
                s = df[c].dropna()
                metrics[c] = {
                    "median": float(s.median()),
                    "q1": float(s.quantile(0.25)),
                    "q3": float(s.quantile(0.75)),
                    "outlier_count": int(((s < s.quantile(0.25) - 1.5 * (s.quantile(0.75) - s.quantile(0.25))) |
                                          (s > s.quantile(0.75) + 1.5 * (s.quantile(0.75) - s.quantile(0.25)))).sum()),
                }
            return self._success(path, f"成功绘制 {len(cols)} 列的箱线图", metrics)
        except Exception as e:
            return self._fail(f"绘制箱线图出错: {e}")

    # ------------------------------------------------------------------
    # 3. 散点图
    # ------------------------------------------------------------------
    def scatter_plot(
        self, df: pd.DataFrame, x_col: str, y_col: str,
        color_col: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 7),
    ) -> Dict[str, Any]:
        """散点图，支持可选的色彩分组。"""
        try:
            if x_col not in df.columns:
                return self._fail(f"列 '{x_col}' 不存在于 DataFrame 中")
            if y_col not in df.columns:
                return self._fail(f"列 '{y_col}' 不存在于 DataFrame中")

            fig, ax = plt.subplots(figsize=figsize)
            if color_col and color_col in df.columns:
                if HAS_SEABORN:
                    sns.scatterplot(data=df, x=x_col, y=y_col, hue=color_col, ax=ax, alpha=0.7, edgecolor="white")
                else:
                    groups = df[color_col].unique()
                    cmap = plt.cm.tab10(np.linspace(0, 1, min(len(groups), 10)))
                    for idx, grp in enumerate(groups):
                        mask = df[color_col] == grp
                        ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                                   label=str(grp), alpha=0.7, color=cmap[idx % len(cmap)], edgecolors="white", s=40)
                    ax.legend(title=color_col, fontsize=8)
            else:
                ax.scatter(df[x_col], df[y_col], alpha=0.6, color="steelblue", edgecolors="white", s=40)

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f"散点图: {y_col} vs {x_col}", fontsize=14)
            fig.tight_layout()
            path = self._save_fig(fig, "scatter")

            # 相关性指标
            valid = df[[x_col, y_col]].dropna()
            corr = float(valid[x_col].corr(valid[y_col]))
            return self._success(path, f"散点图绘制成功 (相关系数: {corr:.4f})",
                                 {"x_col": x_col, "y_col": y_col, "correlation": corr})
        except Exception as e:
            return self._fail(f"绘制散点图出错: {e}")

    # ------------------------------------------------------------------
    # 4. 相关性热力图
    # ------------------------------------------------------------------
    def correlation_heatmap(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None,
        method: str = "pearson", figsize: Tuple[int, int] = (10, 8),
    ) -> Dict[str, Any]:
        """相关性矩阵热力图。"""
        try:
            cols = self._get_numeric_columns(df, columns)
            if len(cols) < 2:
                return self._fail("至少需要 2 个数值列计算相关性")
            corr_matrix = df[cols].corr(method=method)

            fig, ax = plt.subplots(figsize=figsize)
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            cmap = sns.diverging_palette(250, 10, as_cmap=True) if HAS_SEABORN else plt.cm.RdBu_r

            if HAS_SEABORN:
                sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap=cmap,
                            center=0, square=True, linewidths=0.5, ax=ax,
                            cbar_kws={"shrink": 0.8})
            else:
                im = ax.imshow(corr_matrix.values, cmap=cmap, vmin=-1, vmax=1)
                ax.set_xticks(range(len(cols)))
                ax.set_yticks(range(len(cols)))
                ax.set_xticklabels(cols, rotation=45, ha="right")
                ax.set_yticklabels(cols)
                for i in range(len(cols)):
                    for j in range(len(cols)):
                        if not mask[i, j]:
                            ax.text(j, i, f"{corr_matrix.values[i, j]:.2f}",
                                    ha="center", va="center", fontsize=7)
                fig.colorbar(im, ax=ax, shrink=0.8)

            ax.set_title(f"相关性热力图 ({method})", fontsize=14)
            fig.tight_layout()
            path = self._save_fig(fig, "correlation_heatmap")

            # 最高/最低相关对
            flat = corr_matrix.where(~np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)).stack()
            if len(flat) > 0:
                abs_corr = flat.abs().sort_values(ascending=False)
                top_pair = abs_corr.index[0] if len(abs_corr) > 0 else ("N/A", "N/A")
                metrics = {
                    "method": method,
                    "top_correlation": {"pair": list(top_pair), "value": float(corr_matrix.loc[top_pair])} if len(flat) > 0 else None,
                }
            else:
                metrics = {"method": method}
            return self._success(path, f"相关性热力图绘制成功 ({method})", metrics)
        except Exception as e:
            return self._fail(f"绘制相关性热力图出错: {e}")

    # ------------------------------------------------------------------
    # 5. 混淆矩阵
    # ------------------------------------------------------------------
    def confusion_matrix_plot(
        self, y_true, y_pred, labels: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (8, 7),
    ) -> Dict[str, Any]:
        """混淆矩阵可视化。"""
        try:
            y_true_arr = np.asarray(y_true)
            y_pred_arr = np.asarray(y_pred)

            if labels is None:
                classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
            else:
                classes = np.array(labels)

            n_classes = len(classes)
            cm = np.zeros((n_classes, n_classes), dtype=int)
            class_to_idx = {c: i for i, c in enumerate(classes)}
            for t, p in zip(y_true_arr, y_pred_arr):
                if t in class_to_idx and p in class_to_idx:
                    cm[class_to_idx[t], class_to_idx[p]] += 1

            fig, ax = plt.subplots(figsize=figsize)
            if HAS_SEABORN:
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                            xticklabels=classes, yticklabels=classes, ax=ax)
            else:
                im = ax.imshow(cm, cmap=plt.cm.Blues)
                ax.set_xticks(range(n_classes))
                ax.set_yticks(range(n_classes))
                ax.set_xticklabels(classes)
                ax.set_yticklabels(classes)
                for i in range(n_classes):
                    for j in range(n_classes):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                                color="white" if cm[i, j] > cm.max() / 2 else "black")
                fig.colorbar(im, ax=ax)

            ax.set_xlabel("预测值", fontsize=12)
            ax.set_ylabel("真实值", fontsize=12)
            ax.set_title("混淆矩阵", fontsize=14)
            fig.tight_layout()
            path = self._save_fig(fig, "confusion_matrix")

            # 准确率等指标
            total = cm.sum()
            accuracy = float(cm.diagonal().sum() / total) if total > 0 else 0.0
            per_class_acc = {}
            for i, c in enumerate(classes):
                row_sum = cm[i].sum()
                per_class_acc[str(c)] = float(cm[i, i] / row_sum) if row_sum > 0 else 0.0

            return self._success(path, f"混淆矩阵绘制成功 (准确率: {accuracy:.4f})",
                                 {"accuracy": accuracy, "per_class_accuracy": per_class_acc, "n_classes": n_classes})
        except Exception as e:
            return self._fail(f"绘制混淆矩阵出错: {e}")

    # ------------------------------------------------------------------
    # 6. ROC 曲线
    # ------------------------------------------------------------------
    def roc_curve_plot(
        self, y_true, y_score,
        figsize: Tuple[int, int] = (8, 7),
    ) -> Dict[str, Any]:
        """ROC 曲线和 AUC 值。"""
        try:
            from sklearn.metrics import roc_curve, auc as sk_auc

            y_true_arr = np.asarray(y_true)
            y_score_arr = np.asarray(y_score)

            if y_score_arr.ndim == 1:
                # 二分类
                fpr, tpr, thresholds = roc_curve(y_true_arr, y_score_arr)
                roc_auc = float(sk_auc(fpr, tpr))
                fig, ax = plt.subplots(figsize=figsize)
                ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
                ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
                ax.set_xlabel("假阳性率 (FPR)")
                ax.set_ylabel("真阳性率 (TPR)")
                ax.set_title("ROC 曲线", fontsize=14)
                ax.legend(loc="lower right")
                ax.set_xlim([-0.02, 1.02])
                ax.set_ylim([-0.02, 1.02])
                fig.tight_layout()
                path = self._save_fig(fig, "roc_curve")
                return self._success(path, f"ROC 曲线绘制成功 (AUC = {roc_auc:.4f})",
                                     {"auc": roc_auc, "threshold_count": len(thresholds)})
            else:
                # 多分类 OvR
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y_true_arr)
                if len(classes) == 2:
                    fpr, tpr, _ = roc_curve(y_true_arr, y_score_arr[:, 1])
                    roc_auc = float(sk_auc(fpr, tpr))
                    fig, ax = plt.subplots(figsize=figsize)
                    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
                    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
                    ax.legend(loc="lower right")
                    ax.set_xlabel("假阳性率 (FPR)")
                    ax.set_ylabel("真阳性率 (TPR)")
                    ax.set_title("ROC 曲线", fontsize=14)
                    fig.tight_layout()
                    path = self._save_fig(fig, "roc_curve")
                    return self._success(path, f"ROC 曲线绘制成功 (AUC = {roc_auc:.4f})", {"auc": roc_auc})

                # 多分类
                y_bin = label_binarize(y_true_arr, classes=classes)
                fig, ax = plt.subplots(figsize=figsize)
                colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))
                aucs = {}
                for i, (cls, color) in enumerate(zip(classes, colors)):
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_score_arr[:, i])
                    roc_auc = float(sk_auc(fpr, tpr))
                    aucs[str(cls)] = roc_auc
                    ax.plot(fpr, tpr, color=color, lw=2, label=f"Class {cls} (AUC = {roc_auc:.4f})")
                ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
                ax.set_xlabel("假阳性率 (FPR)")
                ax.set_ylabel("真阳性率 (TPR)")
                ax.set_title("多分类 ROC 曲线 (OvR)", fontsize=14)
                ax.legend(loc="lower right", fontsize=8)
                fig.tight_layout()
                path = self._save_fig(fig, "roc_curve")
                return self._success(path, "多分类 ROC 曲线绘制成功", {"aucs": aucs})
        except ImportError:
            return self._fail("需要 scikit-learn 才能绘制 ROC 曲线 (pip install scikit-learn)")
        except Exception as e:
            return self._fail(f"绘制 ROC 曲线出错: {e}")

    # ------------------------------------------------------------------
    # 7. 特征重要性
    # ------------------------------------------------------------------
    def feature_importance_plot(
        self, feature_names: List[str], importance_values,
        top_n: int = 20, figsize: Tuple[int, int] = (10, 7),
    ) -> Dict[str, Any]:
        """水平条形图展示特征重要性。"""
        try:
            names = list(feature_names)
            values = np.asarray(importance_values, dtype=float)

            if len(names) != len(values):
                return self._fail("特征名称和重要性值的数量不匹配")

            # 排序并取 top_n
            indices = np.argsort(values)[::-1][:top_n]
            names_sorted = [names[i] for i in indices]
            values_sorted = values[indices]

            fig, ax = plt.subplots(figsize=figsize)
            y_pos = np.arange(len(names_sorted))
            colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names_sorted)))
            ax.barh(y_pos, values_sorted, color=colors, edgecolor="white", height=0.6)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names_sorted, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("重要性", fontsize=12)
            ax.set_title(f"特征重要性 Top {min(top_n, len(names_sorted))}", fontsize=14)
            fig.tight_layout()
            path = self._save_fig(fig, "feature_importance")

            metrics = {n: float(v) for n, v in zip(names_sorted, values_sorted)}
            return self._success(path, f"特征重要性图绘制成功 (Top {min(top_n, len(names_sorted))})",
                                 {"top_features": metrics})
        except Exception as e:
            return self._fail(f"绘制特征重要性图出错: {e}")

    # ------------------------------------------------------------------
    # 8. 残差图
    # ------------------------------------------------------------------
    def residual_plot(
        self, y_true, y_pred,
        figsize: Tuple[int, int] = (10, 6),
    ) -> Dict[str, Any]:
        """残差 vs 预测值散点图。"""
        try:
            y_true_arr = np.asarray(y_true, dtype=float)
            y_pred_arr = np.asarray(y_pred, dtype=float)
            residuals = y_true_arr - y_pred_arr

            fig, axes = plt.subplots(1, 2, figsize=(figsize[0], figsize[1] // 2 + 2))

            # 左图：残差 vs 预测值
            ax1 = axes[0]
            ax1.scatter(y_pred_arr, residuals, alpha=0.5, color="steelblue", edgecolors="white", s=30)
            ax1.axhline(y=0, color="red", linestyle="--", linewidth=1.5)
            ax1.set_xlabel("预测值")
            ax1.set_ylabel("残差")
            ax1.set_title("残差 vs 预测值")

            # 右图：残差直方图
            ax2 = axes[1]
            ax2.hist(residuals, bins=30, color="steelblue", edgecolor="white", alpha=0.7)
            ax2.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
            ax2.set_xlabel("残差")
            ax2.set_ylabel("频数")
            ax2.set_title("残差分布")

            fig.suptitle("残差分析", fontsize=14, y=1.02)
            fig.tight_layout()
            path = self._save_fig(fig, "residual_plot")

            metrics = {
                "mean_residual": float(np.mean(residuals)),
                "std_residual": float(np.std(residuals)),
                "mae": float(np.mean(np.abs(residuals))),
                "rmse": float(np.sqrt(np.mean(residuals ** 2))),
            }
            return self._success(path, f"残差图绘制成功 (RMSE: {metrics['rmse']:.4f})", metrics)
        except Exception as e:
            return self._fail(f"绘制残差图出错: {e}")

    # ------------------------------------------------------------------
    # 9. 配对图 (Pair Plot)
    # ------------------------------------------------------------------
    def pair_plot(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None,
        hue: Optional[str] = None, figsize: Tuple[int, int] = (12, 12),
    ) -> Dict[str, Any]:
        """配对散点图矩阵。"""
        try:
            cols = self._get_numeric_columns(df, columns)
            if len(cols) < 2:
                return self._fail("至少需要 2 个数值列绘制配对图")
            if len(cols) > 8:
                cols = cols[:8]  # 限制列数避免图太大

            sub_df = df[cols].copy()
            if hue and hue in df.columns:
                sub_df[hue] = df[hue].values

            if HAS_SEABORN:
                g = sns.pairplot(sub_df, hue=hue, diag_kind="kde",
                                 plot_kws={"alpha": 0.5, "s": 20, "edgecolor": "white"},
                                 height=figsize[0] / max(len(cols), 1))
                g.figure.suptitle("配对图", fontsize=14, y=1.02)
                path = self._save_fig(g.figure, "pairplot")
            else:
                # 纯 matplotlib 回退
                n = len(cols)
                fig, axes = plt.subplots(n, n, figsize=figsize)
                for i in range(n):
                    for j in range(n):
                        ax = axes[i][j] if n > 1 else axes
                        if i == j:
                            ax.hist(sub_df[cols[i]].dropna(), bins=20, color="steelblue", alpha=0.7)
                        else:
                            ax.scatter(sub_df[cols[j]], sub_df[cols[i]], alpha=0.4, s=10, color="steelblue")
                        if i == n - 1:
                            ax.set_xlabel(cols[j], fontsize=8)
                        if j == 0:
                            ax.set_ylabel(cols[i], fontsize=8)
                fig.suptitle("配对图", fontsize=14, y=1.01)
                fig.tight_layout()
                path = self._save_fig(fig, "pairplot")

            return self._success(path, f"配对图绘制成功 ({len(cols)} 个变量)", {"columns": cols})
        except Exception as e:
            return self._fail(f"绘制配对图出错: {e}")

    # ------------------------------------------------------------------
    # 10. 前后对比图
    # ------------------------------------------------------------------
    def before_after_comparison(
        self, df_before: pd.DataFrame, df_after: pd.DataFrame,
        columns: Optional[List[str]] = None, title: str = "",
        figsize: Tuple[int, int] = (14, 6),
    ) -> Dict[str, Any]:
        """并排对比处理前后的数据分布。"""
        try:
            # 确定共有数值列
            if columns is not None:
                cols = [c for c in columns if c in df_before.columns and c in df_after.columns
                        and pd.api.types.is_numeric_dtype(df_before[c])
                        and pd.api.types.is_numeric_dtype(df_after[c])]
            else:
                common = set(df_before.columns) & set(df_after.columns)
                cols = sorted([c for c in common
                               if pd.api.types.is_numeric_dtype(df_before[c])
                               and pd.api.types.is_numeric_dtype(df_after[c])])
            if not cols:
                return self._fail("没有可用的共有数值列进行对比")

            n = min(len(cols), 6)  # 最多显示 6 列
            cols = cols[:n]
            ncols = n
            fig, axes = plt.subplots(1, ncols, figsize=figsize)
            if ncols == 1:
                axes = [axes]

            for i, col in enumerate(cols):
                ax = axes[i]
                data_before = df_before[col].dropna()
                data_after = df_after[col].dropna()
                ax.hist(data_before, bins=25, alpha=0.5, color="steelblue", label="处理前", edgecolor="white")
                ax.hist(data_after, bins=25, alpha=0.5, color="coral", label="处理后", edgecolor="white")
                ax.set_title(col, fontsize=10)
                ax.legend(fontsize=8)

            plot_title = title or "处理前后数据对比"
            fig.suptitle(plot_title, fontsize=14, y=1.03)
            fig.tight_layout()
            path = self._save_fig(fig, "before_after")

            metrics = {"compared_columns": cols}
            for col in cols:
                before = df_before[col].dropna()
                after = df_after[col].dropna()
                metrics[col] = {
                    "before_mean": float(before.mean()),
                    "after_mean": float(after.mean()),
                    "before_std": float(before.std()),
                    "after_std": float(after.std()),
                    "before_count": int(len(before)),
                    "after_count": int(len(after)),
                }
            return self._success(path, f"前后对比图绘制成功 ({n} 列)", metrics)
        except Exception as e:
            return self._fail(f"绘制前后对比图出错: {e}")


