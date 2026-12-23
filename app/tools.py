"""Tools the model can call, and the code that runs them."""
import json

from app import config

ESCALATION_CATEGORIES = [
    "safety", "legal", "billing", "account", "delivery", "damaged_item",
    "high_value_refund", "human_requested", "not_in_docs", "other",
]


def _tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


TOOLS = [
    _tool(
        "search_docs",
        "Search the help center. Returns sections with ids you can cite.",
        {"query": {"type": "string", "description": "Short search query"}},
    ),
    _tool(
        "get_order",
        "Look up one of this customer's orders by id, e.g. TG-1001.",
        {"order_id": {"type": "string"}},
    ),
    _tool(
        "send_reply",
        "Finish by answering the customer. Every policy claim must come from a cited section.",
        {
            "message": {"type": "string", "description": "The reply to the customer"},
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of the search_docs sections that support the reply",
            },
        },
    ),
    _tool(
        "escalate",
        "Finish by handing the ticket to a human agent.",
        {
            "category": {"type": "string", "enum": ESCALATION_CATEGORIES},
            "summary": {"type": "string", "description": "What the human needs to know"},
        },
    ),
]


def get_order(order_id: str, customer_email: str) -> dict:
    """The email comes from the logged-in session, never from the model. A prompt
    injection therefore can't read another customer's order."""
    orders = json.loads(config.ORDERS_FILE.read_text(encoding="utf-8"))
    order = orders.get(order_id.strip().upper())
    if order is None or order["email"].lower() != customer_email.strip().lower():
        # Same message in both cases, so it doesn't reveal which ids exist.
        return {"error": "No order with that id on this customer's account."}
    return {"order_id": order_id.strip().upper(), **{k: v for k, v in order.items() if k != "email"}}
