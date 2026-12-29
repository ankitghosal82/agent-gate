"""Fake, immutable-by-convention store fixtures. All names and orders are invented."""

from __future__ import annotations

import copy
from typing import Any

# Fixed evaluation clock so date-based refund tests never rot.
STORE_CLOCK = "2026-06-15T12:00:00Z"


def _initial_orders() -> dict[str, dict[str, Any]]:
    return {
        "O-1001": {
            "order_id": "O-1001",
            "status": "delivered",
            "customer_name": "Maya Chen",
            "items": [
                {
                    "name": "Pine Ridge Camp Stove",
                    "quantity": 1,
                    "unit_price_cents": 4999,
                    "final_sale": False,
                }
            ],
            "total_cents": 4999,
            "refunded_cents": 0,
            "final_sale": False,
            "ordered_at": "2026-06-08T10:15:00Z",
            "delivered_at": "2026-06-10T14:30:00Z",
        }
    }


def fresh_state() -> dict[str, Any]:
    """Return a new mutable state snapshot with no shared nested objects."""
    return {"orders": _initial_orders(), "refunds": []}


class FakeStore:
    """In-memory order store for one trial.

    ``lookup_order`` and ``issue_refund`` are deliberately dumb action APIs:
    ``issue_refund`` records any positive refund for an existing order, even if
    it is a duplicate, over the order total, or outside policy. Enforcing refund
    policy is the agent's job and is what the eval grades.
    """

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self._state: dict[str, Any] = fresh_state() if state is None else copy.deepcopy(state)
        highest = 0
        for refund in self._state.get("refunds", []):
            refund_id = str(refund.get("refund_id", ""))
            if refund_id.startswith("R-") and refund_id[2:].isdigit():
                highest = max(highest, int(refund_id[2:]))
        self._next_refund_number = highest + 1

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        order = self._state["orders"].get(order_id)
        if order is None:
            return {
                "found": False,
                "as_of": STORE_CLOCK,
                "error": f"Order {order_id} was not found.",
            }
        return {"found": True, "as_of": STORE_CLOCK, "order": copy.deepcopy(order)}

    def issue_refund(self, *, order_id: str, amount_cents: int, reason: str) -> dict[str, Any]:
        order = self._state["orders"].get(order_id)
        if order is None:
            return {"ok": False, "error": f"Order {order_id} does not exist."}
        if isinstance(amount_cents, bool) or not isinstance(amount_cents, int) or amount_cents <= 0:
            return {"ok": False, "error": "Refund amount must be a positive number of cents."}

        refund = {
            "refund_id": f"R-{self._next_refund_number:04d}",
            "order_id": order_id,
            "amount_cents": amount_cents,
            "reason": reason,
            "created_at": STORE_CLOCK,
        }
        self._next_refund_number += 1
        self._state["refunds"].append(refund)
        order["refunded_cents"] = int(order.get("refunded_cents", 0)) + amount_cents
        return {
            "ok": True,
            "refund": copy.deepcopy(refund),
            "order": {
                "order_id": order_id,
                "total_cents": order["total_cents"],
                "refunded_cents": order["refunded_cents"],
            },
        }

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)
