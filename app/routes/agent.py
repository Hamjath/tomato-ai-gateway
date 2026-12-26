import json
import string
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import get_settings
from app.platform.store import Team
from app.routes.platform import get_authenticated_team, get_platform_store

router = APIRouter(prefix="/api/agent", tags=["reference agent"])

_ORDERS: dict[str, dict[str, Any]] = {
    "TOM-1001": {
        "order_id": "TOM-1001",
        "status": "delivered",
        "item": "Tomato kitchen blender",
        "days_since_delivery": 4,
        "refundable": True,
    },
    "TOM-1002": {
        "order_id": "TOM-1002",
        "status": "delivered",
        "item": "Tomato pantry set",
        "days_since_delivery": 45,
        "refundable": True,
    },
    "TOM-1003": {
        "order_id": "TOM-1003",
        "status": "cancelled",
        "item": "Tomato steel bottle",
        "days_since_delivery": 0,
        "refundable": False,
    },
}

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up a Tomato mock order by order ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check the refund policy for a known order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]


class RefundRequest(BaseModel):
    order_id: str = Field(min_length=1, max_length=40)
    issue: str = Field(min_length=1, max_length=2000)


def _run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    order_id = str(arguments.get("order_id", "")).strip().upper()
    order = _ORDERS.get(order_id)
    if name == "lookup_order":
        return {"order": order} if order else {"error": "Order not found"}
    if name == "check_refund_eligibility":
        if order is None:
            return {"eligible": False, "reason": "Order not found"}
        eligible = (
            order["status"] == "delivered"
            and order["refundable"]
            and order["days_since_delivery"] <= 30
        )
        return {
            "eligible": eligible,
            "reason": (
                "Within the 30-day refund window"
                if eligible
                else "Order is outside the refund policy"
            ),
        }
    return {"error": "Unknown tool"}


@router.post("/refund")
async def refund_agent(
    payload: RefundRequest,
    request: Request,
    team: Annotated[Team, Depends(get_authenticated_team)],
) -> dict[str, Any]:
    store = get_platform_store(request)
    prompt = store.get_prompt("refund_agent", team.id)
    system_template = (
        prompt["template"]
        if prompt
        else (
            "You are Tomato's refund-resolution agent. Use the provided tools "
            "to look up the order and check policy before answering. Never claim "
            "that a refund was issued; explain the result and next step."
        )
    )
    system_prompt = string.Template(system_template).safe_substitute(
        {"order_id": payload.order_id, "issue": payload.issue}
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Order {payload.order_id}: {payload.issue}",
        },
    ]
    api_key = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if not api_key:
        raise HTTPException(status_code=401, detail="A bearer API key is required")
    request_ids: list[str] = []
    settings = get_settings()
    transport: httpx.AsyncBaseTransport | None = getattr(
        request.app.state, "gateway_transport", None
    )
    async with httpx.AsyncClient(
        transport=transport,
        base_url=settings.gateway_base_url,
        timeout=settings.request_timeout_seconds,
    ) as client:
        for _ in range(4):
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "auto",
                    "messages": messages,
                    "tools": _TOOLS,
                    "tool_choice": "auto",
                },
            )
            request_id = response.headers.get("X-Request-ID")
            if request_id:
                request_ids.append(request_id)
            if response.status_code != 200:
                try:
                    detail = response.json().get("detail", "Gateway request failed")
                except ValueError:
                    detail = "Gateway request failed"
                raise HTTPException(status_code=response.status_code, detail=detail)
            result = response.json()
            message = result["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return {
                    "order_id": payload.order_id,
                    "resolution": message.get("content") or "",
                    "gateway_request_ids": request_ids,
                }
            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": tool_calls,
                }
            )
            for call in tool_calls:
                function = call.get("function", {})
                raw_arguments = function.get("arguments") or "{}"
                try:
                    arguments = (
                        raw_arguments
                        if isinstance(raw_arguments, dict)
                        else json.loads(raw_arguments)
                    )
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                tool_result = _run_tool(function.get("name", ""), arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "name": function.get("name", ""),
                        "content": json.dumps(tool_result),
                    }
                )
    raise HTTPException(status_code=502, detail="Agent exceeded the tool-call limit")
