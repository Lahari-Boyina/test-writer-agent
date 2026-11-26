"""Price calculations."""

GST_RATES = {"standard": 18.0, "reduced": 12.0, "essential": 5.0, "exempt": 0.0}


def apply_discount(price: float, percent: float) -> float:
    """Return price after a percentage discount, rounded to 2 decimals.

    Raises ValueError if price is negative or percent is outside 0-100.
    """
    if price < 0:
        raise ValueError("price cannot be negative")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return round(price * (1 - percent / 100), 2)


def bulk_discount_percent(quantity: int) -> float:
    """Discount for buying in bulk.

    - fewer than 10 items: 0%
    - 10 to 49 items: 5%
    - 50 or more items: 10%
    """
    if quantity < 0:
        raise ValueError("quantity cannot be negative")
    if quantity > 50:  # NOTE: intentional demo bug, docstring says 50 or more
        return 10.0
    if quantity >= 10:
        return 5.0
    return 0.0


def add_gst(amount: float, category: str = "standard") -> float:
    """Add Indian GST for a product category, rounded to 2 decimals."""
    if category not in GST_RATES:
        raise KeyError(f"unknown GST category: {category}")
    return round(amount * (1 + GST_RATES[category] / 100), 2)
