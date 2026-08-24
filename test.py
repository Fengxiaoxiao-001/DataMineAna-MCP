"""DataMineAna 完整集成测试。

测试全流程: load → clean → transform → analyze → model → pipeline_report
所有临时文件生成在 cache/ 中，测试结束后自动清理。
"""
import sys
import os
import time
import traceback

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def create_test_data(path: str, n: int = 200) -> str:
    """创建测试数据集。"""
    np.random.seed(42)
    df = pd.DataFrame({
        "feature1": np.random.randn(n),
        "feature2": np.random.randn(n) * 10 + 5,
        "feature3": np.random.choice(["A", "B", "C"], n),
        "feature4": np.random.uniform(0, 100, n),
        "target_reg": np.random.randn(n) * 10 + 50,
        "target_cls": np.random.choice([0, 1], n),
    })
    # 人工制造缺失值
    mask = np.random.random(n) < 0.1
    df.loc[mask, "feature1"] = np.nan
    mask2 = np.random.random(n) < 0.05
    df.loc[mask2, "feature2"] = np.nan
    df.to_csv(path, index=False)
    return path


def run_tests():
    results = []
    test_data_path = os.path.join("cache", "preprocessing", "_test_data.csv")

    def ok(name, msg=""):
        results.append((name, True, msg))
        print(f"  [PASS] {name}" + (f" -- {msg}" if msg else ""))

    def fail(name, msg=""):
        results.append((name, False, msg))
        print(f"  [FAIL] {name} -- {msg}")

    # ---------------------------------------------------------------
    # 重置单例（确保干净状态）
    # ---------------------------------------------------------------
    from src.tracker.profile_manager import ProfileManager
    from src.tracker.call_tracker import CallTracker
    from src.cache_manager import CacheManager

    ProfileManager.reset()
    CallTracker.reset()
    CacheManager.reset()

    # 创建测试数据
    os.makedirs(os.path.join("cache", "preprocessing"), exist_ok=True)
    create_test_data(test_data_path)
    print(f"Test data created: {test_data_path}")

    # ---------------------------------------------------------------
    # 初始化接口
    # ---------------------------------------------------------------
    from src.mcp_server.server import MCPServer
    server = MCPServer()

    # ---------------------------------------------------------------
    # 1. load_data
    # ---------------------------------------------------------------
    print("\n=== 1. load_data ===")
    try:
        r = server.call_tool("load_data", path=test_data_path)
        import json
        data = json.loads(r)
        if data.get("success"):
            dataset_id = data["dataset_id"]
            ok("load_data", f"dataset_id={dataset_id}, shape={data.get('profile', {}).get('shape')}")
        else:
            fail("load_data", data.get("error", "unknown"))
            return results
    except Exception as e:
        fail("load_data", str(e))
        return results

    # ---------------------------------------------------------------
    # 2. get_profile
    # ---------------------------------------------------------------
    print("\n=== 2. get_profile ===")
    try:
        r = server.call_tool("get_profile", dataset_id=dataset_id)
        data = json.loads(r)
        if data.get("success"):
            profile = data["profile"]
            ok("get_profile", f"shape={profile.get('shape')}, cols={len(profile.get('columns', []))}")
        else:
            fail("get_profile", data.get("error"))
    except Exception as e:
        fail("get_profile", str(e))

    # ---------------------------------------------------------------
    # 3. clean_data
    # ---------------------------------------------------------------
    print("\n=== 3. clean_data ===")
    try:
        r = server.call_tool("clean_data", dataset_id=dataset_id, missing_strategy="mean", drop_duplicates=True)
        data = json.loads(r)
        if data.get("success"):
            ok("clean_data", f"msg={data.get('message', '')[:80]}")
        else:
            fail("clean_data", data.get("error"))
    except Exception as e:
        fail("clean_data", str(e))

    # ---------------------------------------------------------------
    # 4. transform_data
    # ---------------------------------------------------------------
    print("\n=== 4. transform_data ===")
    try:
        r = server.call_tool("transform_data", dataset_id=dataset_id, scale="standard")
        data = json.loads(r)
        if data.get("success"):
            ok("transform_data", f"msg={data.get('message', '')[:80]}")
        else:
            fail("transform_data", data.get("error"))
    except Exception as e:
        fail("transform_data", str(e))

    # ---------------------------------------------------------------
    # 5. analyze_summary
    # ---------------------------------------------------------------
    print("\n=== 5. analyze_summary ===")
    try:
        r = server.call_tool("analyze_summary", dataset_id=dataset_id)
        data = json.loads(r)
        if data.get("success"):
            ok("analyze_summary", f"shape={data.get('shape')}")
        else:
            fail("analyze_summary", data.get("error"))
    except Exception as e:
        fail("analyze_summary", str(e))

    # ---------------------------------------------------------------
    # 6. analyze_correlation
    # ---------------------------------------------------------------
    print("\n=== 6. analyze_correlation ===")
    try:
        r = server.call_tool("analyze_correlation", dataset_id=dataset_id, method="pearson")
        data = json.loads(r)
        if data.get("success"):
            ok("analyze_correlation", f"metrics_keys={list(data.get('metrics', {}).keys())[:5]}")
        else:
            fail("analyze_correlation", data.get("error"))
    except Exception as e:
        fail("analyze_correlation", str(e))

    # ---------------------------------------------------------------
    # 7. analyze_distribution
    # ---------------------------------------------------------------
    print("\n=== 7. analyze_distribution ===")
    try:
        r = server.call_tool("analyze_distribution", dataset_id=dataset_id)
        data = json.loads(r)
        if data.get("success"):
            ok("analyze_distribution", f"shape={data.get('shape')}")
        else:
            fail("analyze_distribution", data.get("error"))
    except Exception as e:
        fail("analyze_distribution", str(e))

    # ---------------------------------------------------------------
    # 8. hypothesis_test
    # ---------------------------------------------------------------
    print("\n=== 8. hypothesis_test ===")
    try:
        r = server.call_tool("hypothesis_test", dataset_id=dataset_id, test_type="normality", column="feature1")
        data = json.loads(r)
        if data.get("success"):
            ok("hypothesis_test", f"metrics={list(data.get('metrics', {}).keys())[:5]}")
        else:
            fail("hypothesis_test", data.get("error"))
    except Exception as e:
        fail("hypothesis_test", str(e))

    # ---------------------------------------------------------------
    # 9. regression
    # ---------------------------------------------------------------
    print("\n=== 9. regression ===")
    try:
        r = server.call_tool("regression", dataset_id=dataset_id, target_column="target_reg", model_type="linear_regression")
        data = json.loads(r)
        if data.get("success"):
            metrics = data.get("metrics", {})
            ok("regression", f"r2={metrics.get('r2', 'N/A'):.4f}, rmse={metrics.get('rmse', 'N/A'):.4f}")
        else:
            fail("regression", data.get("error"))
    except Exception as e:
        fail("regression", str(e))

    # ---------------------------------------------------------------
    # 10. classification
    # ---------------------------------------------------------------
    print("\n=== 10. classification ===")
    try:
        r = server.call_tool("classification", dataset_id=dataset_id, target_column="target_cls", model_type="logistic_regression")
        data = json.loads(r)
        if data.get("success"):
            metrics = data.get("metrics", {})
            ok("classification", f"accuracy={metrics.get('accuracy', 'N/A')}")
        else:
            fail("classification", data.get("error"))
    except Exception as e:
        fail("classification", str(e))

    # ---------------------------------------------------------------
    # 11. clustering
    # ---------------------------------------------------------------
    print("\n=== 11. clustering ===")
    try:
        r = server.call_tool("clustering", dataset_id=dataset_id, model_type="kmeans", n_clusters=3)
        data = json.loads(r)
        if data.get("success"):
            metrics = data.get("metrics", {})
            ok("clustering", f"n_clusters={metrics.get('n_clusters')}, sil={metrics.get('silhouette_score', 'N/A')}")
        else:
            fail("clustering", data.get("error"))
    except Exception as e:
        fail("clustering", str(e))

    # ---------------------------------------------------------------
    # 12. evaluate_model
    # ---------------------------------------------------------------
    print("\n=== 12. evaluate_model ===")
    try:
        r = server.call_tool("evaluate_model", dataset_id=dataset_id, target_column="target_reg", model_type="ridge", cv=3)
        data = json.loads(r)
        if data.get("success"):
            metrics = data.get("metrics", {})
            ok("evaluate_model", f"mean_score={metrics.get('mean_score', 'N/A'):.4f}")
        else:
            fail("evaluate_model", data.get("error"))
    except Exception as e:
        fail("evaluate_model", str(e))

    # ---------------------------------------------------------------
    # 13. split_data
    # ---------------------------------------------------------------
    print("\n=== 13. split_data ===")
    try:
        r = server.call_tool("split_data", dataset_id=dataset_id, method="random")
        data = json.loads(r)
        if data.get("success"):
            splits = data.get("splits", {})
            ok("split_data", f"splits={list(splits.keys())}")
        else:
            fail("split_data", data.get("error"))
    except Exception as e:
        fail("split_data", str(e))

    # ---------------------------------------------------------------
    # 14. get_pipeline_report
    # ---------------------------------------------------------------
    print("\n=== 14. get_pipeline_report ===")
    try:
        r = server.call_tool("get_pipeline_report")
        data = json.loads(r)
        if "total_calls" in data:
            ok("get_pipeline_report", f"total_calls={data['total_calls']}, success={data['success_count']}, fail={data['fail_count']}")
        else:
            fail("get_pipeline_report", "missing total_calls")
    except Exception as e:
        fail("get_pipeline_report", str(e))

    # ---------------------------------------------------------------
    # 15. list_preprocessing_methods
    # ---------------------------------------------------------------
    print("\n=== 15. list_preprocessing_methods ===")
    try:
        r = server.call_tool("list_preprocessing_methods")
        data = json.loads(r)
        if isinstance(data, list):
            ok("list_preprocessing_methods", f"{len(data)} methods")
        else:
            fail("list_preprocessing_methods", f"unexpected type: {type(data)}")
    except Exception as e:
        fail("list_preprocessing_methods", str(e))

    # ---------------------------------------------------------------
    # 16. list_analysis_methods
    # ---------------------------------------------------------------
    print("\n=== 16. list_analysis_methods ===")
    try:
        r = server.call_tool("list_analysis_methods")
        data = json.loads(r)
        if isinstance(data, list):
            ok("list_analysis_methods", f"{len(data)} methods")
        else:
            fail("list_analysis_methods", f"unexpected type: {type(data)}")
    except Exception as e:
        fail("list_analysis_methods", str(e))

    # ---------------------------------------------------------------
    # 17. list_modeling_methods
    # ---------------------------------------------------------------
    print("\n=== 17. list_modeling_methods ===")
    try:
        r = server.call_tool("list_modeling_methods")
        data = json.loads(r)
        if isinstance(data, list):
            ok("list_modeling_methods", f"{len(data)} methods")
        else:
            fail("list_modeling_methods", f"unexpected type: {type(data)}")
    except Exception as e:
        fail("list_modeling_methods", str(e))

    # ---------------------------------------------------------------
    # 18. execute_preprocessing (通用入口)
    # ---------------------------------------------------------------
    print("\n=== 18. execute_preprocessing ===")
    try:
        r = server.call_tool("execute_preprocessing", method_name="handle_missing", dataset_id=dataset_id, strategy="median")
        data = json.loads(r)
        if data.get("success"):
            ok("execute_preprocessing", f"msg={data.get('message', '')[:60]}")
        else:
            fail("execute_preprocessing", data.get("error"))
    except Exception as e:
        fail("execute_preprocessing", str(e))

    # ---------------------------------------------------------------
    # 19. MCP Client 集成
    # ---------------------------------------------------------------
    print("\n=== 19. MCP Client ===")
    try:
        from src.mcp_client.client import MCPClient
        client = MCPClient()
        context = client.get_initial_context()
        has_usage = "MCP" in context.get("mcp_usage", "") or len(context.get("mcp_usage", "")) > 50
        has_api = len(context.get("common_api", "")) > 50
        if has_usage and has_api:
            prompt = client.build_system_prompt()
            ok("MCPClient", f"system_prompt_len={len(prompt)}")
        else:
            fail("MCPClient", f"usage={has_usage}, api={has_api}")
    except Exception as e:
        fail("MCPClient", str(e))

    # ---------------------------------------------------------------
    # 20. cache_stats
    # ---------------------------------------------------------------
    print("\n=== 20. cache_stats ===")
    try:
        r = server.call_tool("cache_stats")
        data = json.loads(r)
        if "total" in data:
            ok("cache_stats", f"total_files={data['total']['file_count']}")
        else:
            fail("cache_stats", "missing total")
    except Exception as e:
        fail("cache_stats", str(e))

    # ---------------------------------------------------------------
    # 21. UI creation test
    # ---------------------------------------------------------------
    print("\\n=== 21. UI create_app ===")
    try:
        from src.ui.app import create_app
        import gradio as gr
        app = create_app()
        if isinstance(app, gr.Blocks):
            ok("UI create_app", "Gradio Blocks created OK")
        else:
            fail("UI create_app", f"unexpected type: {type(app)}")
    except Exception as e:
        fail("UI create_app", str(e))

    # ---------------------------------------------------------------
    # 22. UI launch and close
    # ---------------------------------------------------------------
    print("\\n=== 22. UI launch/close ===")
    try:
        app2 = create_app()
        app2.launch(server_name="127.0.0.1", server_port=7862, prevent_thread_lock=True, show_error=False)
        app2.close()
        ok("UI launch/close", "launched and closed cleanly on port 7862")
    except Exception as e:
        fail("UI launch/close", str(e))

    # ---------------------------------------------------------------
    # 23. Plotting - distribution
    # ---------------------------------------------------------------
    print("\n=== 21. plot_distribution ===")
    try:
        r = server.call_tool("plot_distribution", dataset_id=dataset_id)
        data = json.loads(r)
        if data.get("success") and data.get("image_path"):
            if os.path.exists(data["image_path"]):
                ok("plot_distribution", "image=" + data["image_path"])
            else:
                fail("plot_distribution", "image not found")
        else:
            fail("plot_distribution", data.get("error", "unknown"))
    except Exception as e:
        fail("plot_distribution", str(e))

    # ---------------------------------------------------------------
    # 24. Plotting - box plot
    # ---------------------------------------------------------------
    print("\n=== 24. plot_box ===")
    try:
        r = server.call_tool("plot_box", dataset_id=dataset_id)
        data = json.loads(r)
        if data.get("success"):
            ok("plot_box", "image=" + str(data.get("image_path", "none")))
        else:
            fail("plot_box", data.get("error", "unknown"))
    except Exception as e:
        fail("plot_box", str(e))

    # ---------------------------------------------------------------
    # 25. list_advanced_methods
    # ---------------------------------------------------------------
    print("\n=== 25. list_advanced_methods ===")
    try:
        r = server.call_tool("list_advanced_methods")
        data = json.loads(r)
        if data.get("success") and "methods" in data:
            ok("list_advanced_methods", str(len(data["methods"])) + " methods")
        else:
            fail("list_advanced_methods", data.get("error"))
    except Exception as e:
        fail("list_advanced_methods", str(e))

    # ---------------------------------------------------------------
    # 26. get_method_schema
    # ---------------------------------------------------------------
    print("\n=== 26. get_method_schema ===")
    try:
        r = server.call_tool("get_method_schema", method_name="handle_missing", module="preprocessing")
        data = json.loads(r)
        if data.get("success") and data.get("schema"):
            n_params = len(data["schema"].get("parameters", []))
            ok("get_method_schema", str(n_params) + " parameters")
        else:
            fail("get_method_schema", data.get("error"))
    except Exception as e:
        fail("get_method_schema", str(e))

    # ---------------------------------------------------------------
    # 清理
    # ---------------------------------------------------------------
    print("\n=== Cleanup ===")
    try:
        # 删除测试数据文件
        if os.path.exists(test_data_path):
            os.remove(test_data_path)
        # 清理所有缓存
        r = server.call_tool("clear_cache")
        data = json.loads(r)
        print(f"  Cache cleared: {data} files removed")
        # 重置单例
        ProfileManager.reset()
        CallTracker.reset()
        CacheManager.reset()
        print("  Singletons reset")
    except Exception as e:
        print(f"  Cleanup warning: {e}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("DataMineAna Integration Test")
    print("=" * 60)
    start = time.time()
    results = run_tests()
    elapsed = time.time() - start

    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)
    total = len(results)

    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total} passed, {failed} failed, {elapsed:.2f}s")
    if failed:
        print("\nFailed tests:")
        for name, ok, msg in results:
            if not ok:
                print(f"  - {name}: {msg}")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)
