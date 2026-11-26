"""A shopping cart."""
from __future__ import annotations

from dataclasses import dataclass, field

from .pricing import add_gst, apply_discount, bulk_discount_percent

COUPONS = {"WELCOME10": 10.0, "FESTIVE25": 25.0}


@dataclass
class CartItem:
    name: str
    unit_price: float
    quantity: int = 1

    def subtotal(self) -> float:
        discount = bulk_discount_percent(self.quantity)
        return apply_discount(self.unit_price * self.quantity, discount)


@dataclass
class Cart:
    items: dict[str, CartItem] = field(default_factory=dict)
    coupon: str | None = None

    def add_item(self, name: str, unit_price: float, quantity: int = 1) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if unit_price < 0:
            raise ValueError("unit_price cannot be negative")
        if name in self.items:
            self.items[name].quantity += quantity
        else:
            self.items[name] = CartItem(name, unit_price, quantity)

    def remove_item(self, name: str, quantity: int | None = None) -> None:
        """Remove some or all of an item. Removing more than you have removes it fully."""
        if name not in self.items:
            raise KeyError(f"{name} is not in the cart")
        if quantity is None or quantity >= self.items[name].quantity:
            del self.items[name]
        else:
            self.items[name].quantity -= quantity

    def item_count(self) -> int:
        return sum(item.quantity for item in self.items.values())

    def apply_coupon(self, code: str) -> None:
        code = code.strip().upper()
        if code not in COUPONS:
            raise ValueError(f"invalid coupon: {code}")
        self.coupon = code

    def total(self, gst_category: str = "standard") -> float:
        """Sum of item subtotals, minus coupon, plus GST."""
        subtotal = sum(item.subtotal() for item in self.items.values())
        if self.coupon:
            subtotal = apply_discount(subtotal, COUPONS[self.coupon])
        return add_gst(subtotal, gst_category)
