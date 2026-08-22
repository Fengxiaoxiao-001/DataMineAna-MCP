"""MCP Client —— 中层，和大模型交互。

职责：
1. 管理与大模型的通信
2. 智能传递文档（先常用，再全量）
3. 解析大模型的工具调用请求并转发给 MCP Server
4. 返回结果给大模型
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..mcp_server import MCPServer
from ..common.json_utils import safe_dumps


class MCPClient:
    """MCP Client —— 中层，和大模型交互。"""

    def __init__(self) -> None:
        self._server = MCPServer()
        self._full_docs_sent = False

    def get_initial_context(self) -> Dict[str, str]:
        """获取初始上下文文档（MCP 说明 + 常用接口）。"""
        return {
            "mcp_usage": self._server.get_mcp_usage_docs(),
            "common_api": self._server.get_common_api_docs(),
        }

    def get_full_api_if_needed(self) -> Optional[str]:
        """如果需要更多接口，返回全量接口文档。"""
        if self._full_docs_sent:
            return None
        self._full_docs_sent = True
        return self._server.get_full_api_docs()

    def call_tool(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        try:
            result_json = self._server.call_tool(tool_name, **kwargs)
            result = json.loads(result_json)
            if "error" in result and result.get("success") is False:
                return {"success": False, "error": result["error"], "details": result}
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._server.list_tools()

    def get_common_tools(self) -> List[Dict[str, Any]]:
        return self._server.get_common_tools()

    def format_tool_call_response(self, tool_name: str, result: Dict[str, Any]) -> str:
        if result.get("success"):
            return safe_dumps({"status": "success", "tool": tool_name, "data": result["result"]})
        else:
            return safe_dumps({
                "status": "error", "tool": tool_name,
                "error": result.get("error", "未知错误"),
                "suggestion": "请检查参数是否正确，或尝试 get_full_api 获取完整文档。",
            })

    def handle_model_request(self, request: Dict[str, Any]) -> str:
        action = request.get("action", "")

        if action == "call_tool":
            tool_name = request.get("tool_name", "")
            params = request.get("params", {})
            result = self.call_tool(tool_name, **params)
            return self.format_tool_call_response(tool_name, result)

        elif action == "list_tools":
            return safe_dumps({"status": "success", "tools": self.list_tools()})

        elif action == "get_full_api":
            docs = self.get_full_api_if_needed()
            if docs:
                return safe_dumps({
                    "status": "success", "full_api_docs": docs,
                    "note": "这是完整接口文档。常用接口已在初始上下文中提供。",
                })
            return safe_dumps({"status": "info", "message": "完整接口文档已在之前发送过。"})

        elif action == "get_profile":
            dataset_id = request.get("dataset_id", "")
            result = self.call_tool("get_profile", dataset_id=dataset_id)
            return self.format_tool_call_response("get_profile", result)

        elif action == "get_pipeline_report":
            result = self.call_tool("get_pipeline_report")
            return self.format_tool_call_response("get_pipeline_report", result)

        else:
            return safe_dumps({
                "status": "error", "error": f"未知操作: {action}",
                "available_actions": ["call_tool", "list_tools", "get_full_api", "get_profile", "get_pipeline_report"],
            })

    def build_system_prompt(self) -> str:
        context = self.get_initial_context()
        tools = self.get_common_tools()

        prompt_parts = [
            "# MCP 数学建模工具包",
            "",
            "## 使用说明",
            context.get("mcp_usage", ""),
            "",
            "## 常用接口",
            context.get("common_api", ""),
            "",
            "## 可用工具列表",
        ]
        for tool in tools:
            prompt_parts.append(f"- **{tool['name']}**: {tool['description']}")
        prompt_parts.extend([
            "",
            "## 使用规则",
            "1. 所有数据操作基于 dataset_id，先 load_data 获取 ID",
            "2. 每次工具调用都返回 success/error 状态",
            "3. 使用 return_mode 控制返回内容（summary/full/data/head/tail/sample/path）",
            "4. 如果常用工具不够，请求 get_full_api 获取完整接口文档",
            "5. 使用 get_pipeline_report 获取完整调用步骤（用于写论文）",
        ])
        return "\n".join(prompt_parts)
