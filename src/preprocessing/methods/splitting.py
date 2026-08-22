"""数据集拆分方法集。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


def _save_splits(splits: Dict[str, pd.DataFrame], kwargs: Dict[str, Any]) -> None:
    """尝试通过 ProfileManager 保存拆分数据集。"""
    try:
        from ...tracker.profile_manager import ProfileManager
        pm = ProfileManager()
        dataset_id = kwargs.get("dataset_id")
        if dataset_id:
            for name, split_df in splits.items():
                pm.save_dataset(split_df, name=f"{dataset_id}_{name}")
    except Exception:
        pass


# ======================================================================
# 1. RandomSplitMethod
# ======================================================================
class RandomSplitMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "random_split"

    @property
    def description(self) -> str:
        return "随机拆分数据集。"

    @property
    def category(self) -> str:
        return "splitting"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="train_ratio", type="float", default=0.7,
                         description="训练集比例"),
            ParameterDef(name="valid_ratio", type="float", default=0.15,
                         description="验证集比例"),
            ParameterDef(name="test_ratio", type="float", default=0.15,
                         description="测试集比例"),
            ParameterDef(name="random_state", type="int", default=42,
                         description="随机种子"),
            ParameterDef(name="shuffle", type="bool", default=True,
                         description="是否打乱"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        train_ratio = kwargs.get("train_ratio", 0.7)
        valid_ratio = kwargs.get("valid_ratio", 0.15)
        test_ratio = kwargs.get("test_ratio", 0.15)
        random_state = kwargs.get("random_state", 42)
        shuffle = kwargs.get("shuffle", True)

        total = train_ratio + valid_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            return MethodResult(df=df, success=False,
                                message=f"比例之和应为 1.0，当前为 {total}")

        n = len(df)
        if shuffle:
            indices = df.sample(frac=1, random_state=random_state).index.tolist()
        else:
            indices = df.index.tolist()

        n_train = int(n * train_ratio)
        n_valid = int(n * valid_ratio)

        train_idx = indices[:n_train]
        valid_idx = indices[n_train:n_train + n_valid]
        test_idx = indices[n_train + n_valid:]

        train_df = df.loc[train_idx].reset_index(drop=True)
        valid_df = df.loc[valid_idx].reset_index(drop=True)
        test_df = df.loc[test_idx].reset_index(drop=True)

        splits = {"train": train_df, "valid": valid_df, "test": test_df}
        _save_splits(splits, kwargs)

        return MethodResult(
            df=train_df, success=True,
            message=f"随机拆分完成: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}",
            details={
                "train_id": train_idx, "valid_id": valid_idx, "test_id": test_idx, "train_df": train_df, "valid_df": valid_df, "test_df": test_df,
                "train_shape": train_df.shape, "valid_shape": valid_df.shape,
                "test_shape": test_df.shape,
            },
        )


# ======================================================================
# 2. StratifiedSplitMethod
# ======================================================================
class StratifiedSplitMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "stratified_split"

    @property
    def description(self) -> str:
        return "分层拆分数据集。"

    @property
    def category(self) -> str:
        return "splitting"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标列"),
            ParameterDef(name="train_ratio", type="float", default=0.7,
                         description="训练集比例"),
            ParameterDef(name="valid_ratio", type="float", default=0.15,
                         description="验证集比例"),
            ParameterDef(name="random_state", type="int", default=42,
                         description="随机种子"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        target_column = kwargs.get("target_column")
        train_ratio = kwargs.get("train_ratio", 0.7)
        valid_ratio = kwargs.get("valid_ratio", 0.15)
        random_state = kwargs.get("random_state", 42)

        if not target_column or target_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"必须指定有效的 target_column")

        from sklearn.model_selection import train_test_split
        test_ratio = 1 - train_ratio - valid_ratio

        train_df, temp_df = train_test_split(
            df, test_size=1 - train_ratio, random_state=random_state,
            stratify=df[target_column])

        if valid_ratio > 0:
            valid_size = valid_ratio / (valid_ratio + test_ratio)
            valid_df, test_df = train_test_split(
                temp_df, test_size=1 - valid_size, random_state=random_state,
                stratify=temp_df[target_column])
        else:
            valid_df = pd.DataFrame(columns=df.columns)
            test_df = temp_df

        train_df = train_df.reset_index(drop=True)
        valid_df = valid_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        splits = {"train": train_df, "valid": valid_df, "test": test_df}
        _save_splits(splits, kwargs)

        return MethodResult(
            df=train_df, success=True,
            message=f"分层拆分完成: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}",
            details={
                "train_id": train_df.index.tolist(),
                "valid_id": valid_df.index.tolist(),
                "test_id": test_df.index.tolist(),
                "train_shape": train_df.shape, "valid_shape": valid_df.shape,
                "test_shape": test_df.shape,
            },
        )


# ======================================================================
# 3. TimeSplitMethod
# ======================================================================
class TimeSplitMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "time_split"

    @property
    def description(self) -> str:
        return "按时间顺序拆分数据集。"

    @property
    def category(self) -> str:
        return "splitting"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="time_column", type="str", required=True,
                         description="时间列"),
            ParameterDef(name="train_ratio", type="float", default=0.7,
                         description="训练集比例"),
            ParameterDef(name="valid_ratio", type="float", default=0.15,
                         description="验证集比例"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        time_column = kwargs.get("time_column")
        train_ratio = kwargs.get("train_ratio", 0.7)
        valid_ratio = kwargs.get("valid_ratio", 0.15)

        if not time_column or time_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {time_column} 不存在")

        result = df.copy()
        result[time_column] = pd.to_datetime(result[time_column], errors="coerce")
        result = result.sort_values(time_column).reset_index(drop=True)

        n = len(result)
        n_train = int(n * train_ratio)
        n_valid = int(n * valid_ratio)

        train_df = result.iloc[:n_train].reset_index(drop=True)
        valid_df = result.iloc[n_train:n_train + n_valid].reset_index(drop=True)
        test_df = result.iloc[n_train + n_valid:].reset_index(drop=True)

        splits = {"train": train_df, "valid": valid_df, "test": test_df}
        _save_splits(splits, kwargs)

        return MethodResult(
            df=train_df, success=True,
            message=f"时间拆分完成: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}",
            details={
                "train_id": list(range(n_train)),
                "valid_id": list(range(n_train, n_train + n_valid)),
                "test_id": list(range(n_train + n_valid, n)),
                "train_shape": train_df.shape, "valid_shape": valid_df.shape,
                "test_shape": test_df.shape,
            },
        )


# ======================================================================
# 4. GroupSplitMethod
# ======================================================================
class GroupSplitMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "group_split"

    @property
    def description(self) -> str:
        return "按分组拆分数据集。"

    @property
    def category(self) -> str:
        return "splitting"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列"),
            ParameterDef(name="train_ratio", type="float", default=0.7,
                         description="训练集比例"),
            ParameterDef(name="valid_ratio", type="float", default=0.15,
                         description="验证集比例"),
            ParameterDef(name="random_state", type="int", default=42,
                         description="随机种子"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        group_column = kwargs.get("group_column")
        train_ratio = kwargs.get("train_ratio", 0.7)
        valid_ratio = kwargs.get("valid_ratio", 0.15)
        random_state = kwargs.get("random_state", 42)

        if not group_column or group_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {group_column} 不存在")

        groups = df[group_column].unique()
        rng = np.random.RandomState(random_state)
        shuffled = rng.permutation(groups)

        n_groups = len(shuffled)
        n_train = int(n_groups * train_ratio)
        n_valid = int(n_groups * valid_ratio)

        train_groups = set(shuffled[:n_train])
        valid_groups = set(shuffled[n_train:n_train + n_valid])
        test_groups = set(shuffled[n_train + n_valid:])

        train_df = df[df[group_column].isin(train_groups)].reset_index(drop=True)
        valid_df = df[df[group_column].isin(valid_groups)].reset_index(drop=True)
        test_df = df[df[group_column].isin(test_groups)].reset_index(drop=True)

        splits = {"train": train_df, "valid": valid_df, "test": test_df}
        _save_splits(splits, kwargs)

        return MethodResult(
            df=train_df, success=True,
            message=f"分组拆分完成: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}",
            details={
                "train_id": train_df.index.tolist(),
                "valid_id": valid_df.index.tolist(),
                "test_id": test_df.index.tolist(),
                "train_shape": train_df.shape, "valid_shape": valid_df.shape,
                "test_shape": test_df.shape,
                "train_groups": list(train_groups),
                "valid_groups": list(valid_groups),
                "test_groups": list(test_groups),
            },
        )


# ======================================================================
# 5. KfoldSplitMethod
# ======================================================================
class KfoldSplitMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "kfold_split"

    @property
    def description(self) -> str:
        return "K 折交叉验证拆分。"

    @property
    def category(self) -> str:
        return "splitting"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="n_splits", type="int", default=5,
                         description="折数"),
            ParameterDef(name="shuffle", type="bool", default=True,
                         description="是否打乱"),
            ParameterDef(name="random_state", type="int", default=42,
                         description="随机种子"),
            ParameterDef(name="target_column", type="str", default=None,
                         description="目标列（用于分层）"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        n_splits = kwargs.get("n_splits", 5)
        shuffle = kwargs.get("shuffle", True)
        random_state = kwargs.get("random_state", 42)
        target_column = kwargs.get("target_column")

        if n_splits < 2:
            return MethodResult(df=df, success=False,
                                message="n_splits 必须 >= 2")

        if target_column and target_column in df.columns:
            from sklearn.model_selection import StratifiedKFold
            kf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle,
                                 random_state=random_state if shuffle else None)
            splits_iter = kf.split(df, df[target_column])
        else:
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=n_splits, shuffle=shuffle,
                       random_state=random_state if shuffle else None)
            splits_iter = kf.split(df)

        fold_info = []
        first_train = None
        for fold_idx, (train_idx, test_idx) in enumerate(splits_iter):
            if first_train is None:
                first_train = df.iloc[train_idx].reset_index(drop=True)
            fold_info.append({
                "fold": fold_idx,
                "train_indices": train_idx.tolist(),
                "test_indices": test_idx.tolist(),
                "train_size": len(train_idx),
                "test_size": len(test_idx),
            })

        if first_train is None:
            first_train = df

        return MethodResult(
            df=first_train, success=True,
            message=f"K 折拆分完成 (n_splits={n_splits})",
            details={
                "n_folds": n_splits,
                "folds": fold_info,
                "train_shape": first_train.shape,
            },
        )


