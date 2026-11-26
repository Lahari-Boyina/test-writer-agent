"""
A scripted "fake LLM" run on sample_project. It replays exactly the tool calls a
good agent makes, INCLUDING a mistake and a fix, so you can watch the whole
pipeline work offline, for free, with no API key:

    python evals/run_eval.py --demo

It's also used by the automated tests in tests/.
"""
from core.testing import ScriptedLLM, call, say

PRICING_V1 = '''import pytest
from shopkit.pricing import add_gst, apply_discount, bulk_discount_percent


def test_bulk_discount_at_fifty_items():
    assert bulk_discount_percent(50) == 10.0
'''

PRICING_V2 = '''import pytest
from shopkit.pricing import add_gst, apply_discount, bulk_discount_percent


@pytest.mark.parametrize("price, percent, expected", [
    (100, 10, 90.0),
    (100, 0, 100.0),
    (100, 100, 0.0),
    (199.99, 15, 169.99),
    (0, 50, 0.0),
])
def test_apply_discount(price, percent, expected):
    assert apply_discount(price, percent) == pytest.approx(expected)


def test_apply_discount_rejects_negative_price():
    with pytest.raises(ValueError):
        apply_discount(-1, 10)


@pytest.mark.parametrize("percent", [-1, 101])
def test_apply_discount_rejects_out_of_range_percent(percent):
    with pytest.raises(ValueError):
        apply_discount(100, percent)


@pytest.mark.parametrize("quantity, expected", [
    (0, 0.0), (9, 0.0), (10, 5.0), (49, 5.0), (51, 10.0), (100, 10.0),
])
def test_bulk_discount_percent(quantity, expected):
    assert bulk_discount_percent(quantity) == expected


@pytest.mark.xfail(reason="POSSIBLE BUG: bulk_discount_percent(50) returns 5%, "
                          "but the docstring says 50 or more items get 10% (uses > instead of >=)",
                   strict=True)
def test_bulk_discount_at_exactly_fifty_items():
    assert bulk_discount_percent(50) == 10.0


def test_bulk_discount_rejects_negative_quantity():
    with pytest.raises(ValueError):
        bulk_discount_percent(-1)


@pytest.mark.parametrize("category, expected", [
    ("standard", 118.0), ("reduced", 112.0), ("essential", 105.0), ("exempt", 100.0),
])
def test_add_gst_per_category(category, expected):
    assert add_gst(100, category) == pytest.approx(expected)


def test_add_gst_defaults_to_standard_rate():
    assert add_gst(200) == pytest.approx(236.0)


def test_add_gst_unknown_category():
    with pytest.raises(KeyError):
        add_gst(100, "luxury")
'''

TEXT_TESTS = '''import pytest
from shopkit.text import parse_price, slugify, truncate


@pytest.mark.parametrize("text, expected", [
    ("Blue Cotton T-Shirt!", "blue-cotton-t-shirt"),
    ("  Hello   World  ", "hello-world"),
    ("already-a-slug", "already-a-slug"),
    ("!!!", ""),
])
def test_slugify(text, expected):
    assert slugify(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("₹1,299.50", 1299.5),
    ("Rs. 499", 499.0),
    ("Rs 499", 499.0),
    ("INR 2,000", 2000.0),
    ("1299", 1299.0),
    ("  ₹99.9 ", 99.9),
])
def test_parse_price(text, expected):
    assert parse_price(text) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["abc", "12.345", "", "₹", "-5"])
def test_parse_price_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_price(bad)


def test_truncate_short_text_unchanged():
    assert truncate("hello", 10) == "hello"


def test_truncate_exact_length_unchanged():
    assert truncate("hello", 5) == "hello"


def test_truncate_long_text():
    assert truncate("hello world", 8) == "hello..."


def test_truncate_custom_suffix():
    assert truncate("hello world", 6, suffix="~") == "hello~"


def test_truncate_rejects_max_length_shorter_than_suffix():
    with pytest.raises(ValueError):
        truncate("hello", 2)
'''

CART_TESTS = '''import pytest
from shopkit.cart import Cart, CartItem


def test_new_cart_is_empty():
    cart = Cart()
    assert cart.item_count() == 0
    assert cart.total() == 0.0


def test_add_same_item_twice_merges_quantity():
    cart = Cart()
    cart.add_item("pen", 10.0, 2)
    cart.add_item("pen", 10.0, 3)
    assert cart.item_count() == 5
    assert len(cart.items) == 1


@pytest.mark.parametrize("quantity", [0, -1])
def test_add_item_rejects_non_positive_quantity(quantity):
    with pytest.raises(ValueError):
        Cart().add_item("pen", 10.0, quantity)


def test_add_item_rejects_negative_price():
    with pytest.raises(ValueError):
        Cart().add_item("pen", -1.0)


def test_remove_part_of_an_item():
    cart = Cart()
    cart.add_item("pen", 10.0, 5)
    cart.remove_item("pen", 2)
    assert cart.item_count() == 3


@pytest.mark.parametrize("quantity", [None, 5, 99])
def test_remove_all_of_an_item(quantity):
    cart = Cart()
    cart.add_item("pen", 10.0, 5)
    cart.remove_item("pen", quantity)
    assert "pen" not in cart.items


def test_remove_missing_item_raises():
    with pytest.raises(KeyError):
        Cart().remove_item("pen")


def test_total_adds_standard_gst():
    cart = Cart()
    cart.add_item("pen", 10.0, 2)          # 20.00
    assert cart.total() == pytest.approx(23.6)


def test_total_with_other_gst_category():
    cart = Cart()
    cart.add_item("rice", 100.0)           # 100.00 + 5%
    assert cart.total("essential") == pytest.approx(105.0)


def test_total_applies_bulk_discount():
    cart = Cart()
    cart.add_item("notebook", 100.0, 10)   # 1000 - 5% = 950, + 18% GST
    assert cart.total() == pytest.approx(1121.0)


def test_coupon_is_case_and_space_insensitive():
    cart = Cart()
    cart.add_item("pen", 10.0, 2)
    cart.apply_coupon("  welcome10 ")
    assert cart.coupon == "WELCOME10"
    assert cart.total() == pytest.approx(21.24)   # 20 - 10% = 18, + 18%


def test_invalid_coupon_raises():
    with pytest.raises(ValueError):
        Cart().apply_coupon("FREE100")


def test_cart_item_subtotal():
    assert CartItem("pen", 10.0, 3).subtotal() == pytest.approx(30.0)
'''


def reference_llm() -> ScriptedLLM:
    """Order matches the runner: lowest coverage first -> pricing, text, cart."""
    return ScriptedLLM([
        # --- shopkit/pricing.py : includes a failing first try, then a fix
        call("read_file", 1, path="shopkit/pricing.py"),
        call("write_test_file", 2, filename="test_gen_shopkit_pricing.py", content=PRICING_V1),
        call("run_tests", 3, filename="test_gen_shopkit_pricing.py"),
        # (sees the failure: code says 5% at 50 items, docstring says 10% -> possible bug)
        call("write_test_file", 4, filename="test_gen_shopkit_pricing.py", content=PRICING_V2),
        call("run_tests", 5, filename="test_gen_shopkit_pricing.py"),
        call("measure_coverage", 6, file="shopkit/pricing.py"),
        say("COVERAGE: 100%\nTESTS: 22\nPOSSIBLE BUGS:\n- bulk_discount_percent(50) gives 5%, "
            "docstring says 10%\nNOTES: none"),
        # --- shopkit/text.py
        call("read_file", 7, path="shopkit/text.py"),
        call("write_test_file", 8, filename="test_gen_shopkit_text.py", content=TEXT_TESTS),
        call("run_tests", 9, filename="test_gen_shopkit_text.py"),
        call("measure_coverage", 10, file="shopkit/text.py"),
        say("COVERAGE: 100%\nTESTS: 20\nPOSSIBLE BUGS: none\nNOTES: none"),
        # --- shopkit/cart.py
        call("read_file", 11, path="shopkit/cart.py"),
        call("read_file", 12, path="shopkit/pricing.py"),
        call("write_test_file", 13, filename="test_gen_shopkit_cart.py", content=CART_TESTS),
        call("run_tests", 14, filename="test_gen_shopkit_cart.py"),
        call("measure_coverage", 15, file="shopkit/cart.py"),
        say("COVERAGE: 100%\nTESTS: 16\nPOSSIBLE BUGS: none\nNOTES: none"),
    ])
