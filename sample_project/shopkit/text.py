"""Text helpers."""
import re


def slugify(text: str) -> str:
    """'Blue Cotton T-Shirt!' -> 'blue-cotton-t-shirt'"""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def parse_price(text: str) -> float:
    """Parse prices like '₹1,299.50', 'Rs. 499', '1299' into a float."""
    cleaned = text.strip()
    for prefix in ("₹", "Rs.", "Rs", "INR"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    cleaned = cleaned.replace(",", "").strip()
    if not re.fullmatch(r"\d+(\.\d{1,2})?", cleaned):
        raise ValueError(f"not a valid price: {text!r}")
    return float(cleaned)


def truncate(text: str, max_length: int, suffix: str = "...") -> str:
    """Shorten text to max_length characters including the suffix."""
    if max_length < len(suffix):
        raise ValueError("max_length must be at least the suffix length")
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix
