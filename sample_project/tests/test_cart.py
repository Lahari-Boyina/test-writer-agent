from shopkit.cart import Cart


def test_add_item():
    cart = Cart()
    cart.add_item("pen", 10.0, 2)
    assert cart.item_count() == 2
