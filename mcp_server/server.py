"""MCP Server exposing Vision and Guideline RAG tools for Lung CT agents."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from mcp.server.mcpserver import MCPServer

from mcp_server.tools import (
    detect_nodules as _detect_nodules,
    preprocess_ct as _preprocess_ct,
    search_guidelines as _search_guidelines,
    segment_fibrosis as _segment_fibrosis,
)

mcp = MCPServer(
    name="lung-ct-tools",
    instructions=(
        "MCP Server cung cấp 4 công cụ Vision và Hybrid RAG cho hệ đa tác tử đọc CT phổi: "
        "preprocess_ct, detect_nodules, segment_fibrosis, search_guidelines."
    ),
)


@mcp.tool()
def preprocess_ct(study_id: str, input_path: str | None = None) -> dict[str, Any]:
    """Tiền xử lý ảnh CT ngực (ẩn danh DICOM PS3.15, resample 1mm, tách thùy phổi)."""
    return _preprocess_ct(study_id=study_id, input_path=input_path)


@mcp.tool()
def detect_nodules(
    study_id: str,
    ct_path: str | None = None,
    lung_mask_path: str | None = None,
) -> dict[str, Any]:
    """Phát hiện nốt phổi 3D và trả về JSON kích thước, thể tích, mật độ, thùy phổi."""
    return _detect_nodules(study_id=study_id, ct_path=ct_path, lung_mask_path=lung_mask_path)


@mcp.tool()
def segment_fibrosis(
    study_id: str,
    ct_path: str | None = None,
    lung_mask_path: str | None = None,
) -> dict[str, Any]:
    """Phân đoạn và định lượng tỷ lệ % xơ phổi toàn phổi và theo 5 thùy."""
    return _segment_fibrosis(study_id=study_id, ct_path=ct_path, lung_mask_path=lung_mask_path)


@mcp.tool()
def search_guidelines(
    query: str,
    clinical_context: str = "unknown",
    risk_level: str = "unknown",
    top_k: int = 3,
) -> dict[str, Any]:
    """Tra cứu hướng dẫn lâm sàng (Lung-RADS, Fleischner 2017, IPF)."""
    return _search_guidelines(
        query=query,
        clinical_context=clinical_context,
        risk_level=risk_level,
        top_k=top_k,
    )


async def call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke a registered MCP tool by name through the MCPServer instance."""
    result = await mcp.call_tool(name, arguments)
    if result.is_error:
        message = result.content[0].text if result.content else f"MCP tool {name} failed"
        raise RuntimeError(message)
    if result.structured_content is not None:
        return dict(result.structured_content)
    return {}


def call_mcp_tool_sync(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Synchronously invoke an MCP tool, safely handling active event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(call_mcp_tool(name, arguments))

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, call_mcp_tool(name, arguments)).result()


if __name__ == "__main__":
    mcp.run(transport="stdio")
