"""数据预处理接口——暴露给 MCP Server 的统一入口。

通过 PreprocessingLoader 加载所有方法类，接口类不直接暴露方法类。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..common.json_utils import safe_dumps
from ..tracker import ProfileManager, CallTracker
from ..cache_manager import CacheManager
from .data_loader import DataLoader
from .loader import get_preprocessing_loader


class PreprocessingInterface:
    """数据预处理统一接口类。"""

    def __init__(self) -> None:
        self._pm = ProfileManager()
        self._tracker = CallTracker()
        self._cache = CacheManager()
        self._loader = DataLoader()
        self._method_loader = get_preprocessing_loader()

    def _get_df(self, dataset_id: str) -> pd.DataFrame:
        profile = self._pm.get(dataset_id)
        source = profile.source_path
        if not source:
            raise ValueError(f"数据集 {dataset_id} 无来源路径")
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"数据文件不存在: {p}")
        suffix = p.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(p)
        elif suffix in (".xls", ".xlsx"):
            return pd.read_excel(p)
        elif suffix == ".parquet":
            return pd.read_parquet(p)
        elif suffix == ".json":
            return pd.read_json(p)
        return pd.read_csv(p)

    def _save_and_update(self, df: pd.DataFrame, dataset_id: str, step: str) -> None:
        self._pm.refresh(dataset_id, df)
        self._pm.add_history(dataset_id, step, f"shape={df.shape}")
        cache_path = self._cache.get_path("preprocessing", f"{dataset_id}.csv")
        df.to_csv(cache_path, index=False)
        profile = self._pm.get(dataset_id)
        profile.source_path = str(cache_path)

    def _format_return(
        self, df: pd.DataFrame, dataset_id: str,
        return_mode: str = "summary", message: str = "",
        metrics: Optional[Dict] = None, details: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        profile = self._pm.get(dataset_id)
        if return_mode == "summary":
            return {
                "success": True, "return_mode": "summary",
                "dataset_id": dataset_id,
                "profile": profile.summary(),
                "message": message,
                "metrics": metrics or {},
            }
        elif return_mode == "full":
            return {
                "success": True, "return_mode": "full",
                "dataset_id": dataset_id,
                "profile": profile.to_dict(),
                "message": message,
                "metrics": metrics or {},
                "details": details or {},
            }
        elif return_mode == "data":
            return {
                "success": True, "return_mode": "data",
                "dataset_id": dataset_id,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "data": df.head(200).to_dict(orient="records"),
                "message": message,
            }
        elif return_mode == "head":
            return {
                "success": True, "return_mode": "head",
                "dataset_id": dataset_id,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "head": df.head(5).to_dict(orient="records"),
            }
        elif return_mode == "tail":
            return {
                "success": True, "return_mode": "tail",
                "dataset_id": dataset_id,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "tail": df.tail(5).to_dict(orient="records"),
            }
        elif return_mode == "sample":
            return {
                "success": True, "return_mode": "sample",
                "dataset_id": dataset_id,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "sample": df.sample(min(5, len(df)), random_state=42).to_dict(orient="records"),
            }
        elif return_mode == "path":
            return {
                "success": True, "return_mode": "path",
                "dataset_id": dataset_id,
                "path": profile.source_path,
            }
        else:
            return {
                "success": True, "dataset_id": dataset_id,
                "profile": profile.summary(), "message": message,
            }

    def execute_method(
        self, method_name: str, dataset_id: str,
        return_mode: str = "summary", **kwargs: Any,
    ) -> Dict[str, Any]:
        record = self._tracker.before_call(
            method_name, "preprocessing",
            {"dataset_id": dataset_id, "return_mode": return_mode, **kwargs},
            input_dataset_id=dataset_id,
        )
        try:
            df = self._get_df(dataset_id)
            result = self._method_loader.execute_safe(method_name, df, **kwargs)
            if not result.success:
                self._tracker.after_call(record, None, success=False, error=result.message)
                return {"success": False, "error": result.message}
            self._save_and_update(result.df, dataset_id, method_name)
            ret = self._format_return(
                result.df, dataset_id, return_mode,
                message=result.message, metrics=result.metrics, details=result.details,
            )
            self._tracker.after_call(record, ret, success=True, output_dataset_id=dataset_id)
            return ret
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def load(
        self, path: str, *, file_type: Optional[str] = None,
        encoding: Optional[str] = None, columns: Optional[List[str]] = None,
        lazy: bool = False, chunksize: int = 10000,
        return_mode: str = "summary", **kwargs: Any,
    ) -> Dict[str, Any]:
        record = self._tracker.before_call(
            "load_data", "preprocessing",
            {"path": path, "file_type": file_type, "columns": columns, "lazy": lazy},
        )
        try:
            dataset_id = self._loader.load(
                path, file_type=file_type, encoding=encoding,
                columns=columns, lazy=lazy, chunksize=chunksize, **kwargs,
            )
            df = self._get_df(dataset_id)
            ret = self._format_return(df, dataset_id, return_mode, message=f"Loaded: {path}")
            self._tracker.after_call(record, ret, success=True, output_dataset_id=dataset_id)
            return ret
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def clean(
        self, dataset_id: str, *,
        missing_strategy: Optional[str] = None,
        missing_columns: Optional[List[str]] = None,
        drop_duplicates: bool = True,
        duplicate_subset: Optional[List[str]] = None,
        handle_outliers: bool = False,
        outlier_method: str = "iqr",
        outlier_action: str = "cap",
        convert_types: Optional[Dict[str, str]] = None,
        return_mode: str = "summary",
    ) -> Dict[str, Any]:
        params = {
            "dataset_id": dataset_id, "missing_strategy": missing_strategy,
            "drop_duplicates": drop_duplicates, "handle_outliers": handle_outliers,
        }
        record = self._tracker.before_call("clean_data", "preprocessing", params, input_dataset_id=dataset_id)
        try:
            df = self._get_df(dataset_id)
            steps_applied = []
            if missing_strategy:
                res = self._method_loader.execute_safe("handle_missing", df, strategy=missing_strategy, columns=missing_columns)
                if res.success:
                    df = res.df
                    steps_applied.append(f"handle_missing({missing_strategy})")
            if drop_duplicates:
                res = self._method_loader.execute_safe("drop_duplicates", df, subset=duplicate_subset)
                if res.success:
                    df = res.df
                    steps_applied.append("drop_duplicates")
            if handle_outliers:
                res = self._method_loader.execute_safe("handle_outliers", df, method=outlier_method, action=outlier_action)
                if res.success:
                    df = res.df
                    steps_applied.append(f"handle_outliers({outlier_method})")
            if convert_types:
                res = self._method_loader.execute_safe("convert_types", df, type_map=convert_types)
                if res.success:
                    df = res.df
                    steps_applied.append("convert_types")
            self._save_and_update(df, dataset_id, "clean_data")
            ret = self._format_return(
                df, dataset_id, return_mode,
                message=f"cleaned: {steps_applied}", metrics={"steps": steps_applied},
            )
            self._tracker.after_call(record, ret, success=True, output_dataset_id=dataset_id)
            return ret
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def transform(
        self, dataset_id: str, *,
        scale: Optional[str] = None,
        scale_columns: Optional[List[str]] = None,
        log_transform: bool = False,
        log_columns: Optional[List[str]] = None,
        one_hot: bool = False,
        one_hot_columns: Optional[List[str]] = None,
        datetime_column: Optional[str] = None,
        binning: Optional[Dict[str, Any]] = None,
        return_mode: str = "summary",
    ) -> Dict[str, Any]:
        params = {
            "dataset_id": dataset_id, "scale": scale,
            "log_transform": log_transform, "one_hot": one_hot,
        }
        record = self._tracker.before_call("transform_data", "preprocessing", params, input_dataset_id=dataset_id)
        try:
            df = self._get_df(dataset_id)
            steps_applied = []
            if scale:
                res = self._method_loader.execute_safe("scale", df, method=scale, columns=scale_columns)
                if res.success:
                    df = res.df
                    steps_applied.append(f"scale({scale})")
            if log_transform:
                res = self._method_loader.execute_safe("log_transform", df, columns=log_columns)
                if res.success:
                    df = res.df
                    steps_applied.append("log_transform")
            if one_hot:
                res = self._method_loader.execute_safe("one_hot_encode", df, columns=one_hot_columns)
                if res.success:
                    df = res.df
                    steps_applied.append("one_hot_encode")
            if datetime_column:
                res = self._method_loader.execute_safe("datetime_features", df, column=datetime_column)
                if res.success:
                    df = res.df
                    steps_applied.append(f"datetime_features({datetime_column})")
            if binning:
                res = self._method_loader.execute_safe("binning", df, **binning)
                if res.success:
                    df = res.df
                    steps_applied.append("binning")
            self._save_and_update(df, dataset_id, "transform_data")
            ret = self._format_return(
                df, dataset_id, return_mode,
                message=f"transformed: {steps_applied}", metrics={"steps": steps_applied},
            )
            self._tracker.after_call(record, ret, success=True, output_dataset_id=dataset_id)
            return ret
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def split(
        self, dataset_id: str, *, method: str = "random",
        return_mode: str = "summary", **kwargs: Any,
    ) -> Dict[str, Any]:
        method_map = {
            "random": "random_split", "stratified": "stratified_split",
            "time": "time_split", "group": "group_split", "kfold": "kfold_split",
        }
        method_name = method_map.get(method, method)
        record = self._tracker.before_call(
            "split_data", "preprocessing", {"dataset_id": dataset_id, "method": method},
            input_dataset_id=dataset_id,
        )
        try:
            df = self._get_df(dataset_id)
            result = self._method_loader.execute_safe(method_name, df, dataset_id=dataset_id, **kwargs)
            if not result.success:
                self._tracker.after_call(record, None, success=False, error=result.message)
                return {"success": False, "error": result.message}
            details = result.details
            split_info: Dict[str, Any] = {"method": method, "splits": {}}
            for key in ["train", "valid", "test"]:
                if f"{key}_df" in details:
                    split_df = details[f"{key}_df"]
                    new_id = self._pm.generate_id(prefix=f"{key}")
                    self._pm.register_dataframe(split_df, dataset_id=new_id, name=f"{key}_{dataset_id}")
                    cache_path = self._cache.get_path("preprocessing", f"{new_id}.csv")
                    split_df.to_csv(cache_path, index=False)
                    self._pm.get(new_id).source_path = str(cache_path)
                    split_info["splits"][key] = {"dataset_id": new_id, "shape": list(split_df.shape)}
            if "folds" in details:
                split_info["n_folds"] = len(details["folds"])
            self._tracker.after_call(record, split_info, success=True)
            return {"success": True, **split_info}
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def profile(self, dataset_id: str, return_mode: str = "full") -> Dict[str, Any]:
        try:
            p = self._pm.get(dataset_id)
            if return_mode == "summary":
                return {"success": True, "profile": p.summary()}
            return {"success": True, "profile": p.to_dict()}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def reduce(self, dataset_id: str, *, method: str = "missing_rate", threshold: float = 0.9, columns: Optional[List[str]] = None, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("select_features", dataset_id, return_mode=return_mode, method=method, threshold=threshold, columns=columns)

    def pca(self, dataset_id: str, *, n_components: int = 2, columns: Optional[List[str]] = None, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("pca", dataset_id, return_mode=return_mode, n_components=n_components, columns=columns)

    def list_datasets(self) -> List[str]:
        return self._pm.list_all()

    def delete_dataset(self, dataset_id: str) -> bool:
        profile = self._pm.get(dataset_id)
        if profile.source_path:
            p = Path(profile.source_path)
            if p.exists():
                p.unlink()
        return self._pm.unregister(dataset_id)
