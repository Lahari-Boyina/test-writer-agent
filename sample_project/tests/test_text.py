from shopkit.text import slugify


def test_slugify_basic():
    assert slugify("Blue Cotton T-Shirt!") == "blue-cotton-t-shirt"
