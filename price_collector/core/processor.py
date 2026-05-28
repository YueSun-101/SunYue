import hashlib
from dataclasses import asdict
from typing import List

from .scraper import Product


class DataProcessor:
    def __init__(self, products: List[Product]):
        self.products = products

    def deduplicate(self) -> "DataProcessor":
        seen = set()
        unique = []
        for p in self.products:
            key = hashlib.md5(f"{p.name}_{p.platform}_{p.shop_name}".encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                unique.append(p)
        self.products = unique
        return self

    def sort_by_price(self, ascending: bool = True) -> "DataProcessor":
        self.products.sort(key=lambda x: x.price, reverse=not ascending)
        return self

    def filter_by_price(self, min_price: float = 0, max_price: float = float("inf")) -> "DataProcessor":
        self.products = [p for p in self.products if min_price <= p.price <= max_price]
        return self

    def add_value_score(self) -> "DataProcessor":
        if not self.products:
            return self
        max_sales = max(p.sales for p in self.products)
        min_price = min(p.price for p in self.products) or 1
        for p in self.products:
            normalized_sales = p.sales / max_sales if max_sales else 0
            price_score = min_price / p.price if p.price else 0
            rating_score = p.shop_rating / 5.0
            p.raw_data["value_score"] = round(
                (normalized_sales * 0.4 + price_score * 0.4 + rating_score * 0.2) * 100, 2
            )
        return self

    def get_best_value(self, top_n: int = 5) -> List[Product]:
        scored = [p for p in self.products if "value_score" in p.raw_data]
        scored.sort(key=lambda x: x.raw_data.get("value_score", 0), reverse=True)
        return scored[:top_n]

    def to_dicts(self) -> List[dict]:
        return [asdict(p) for p in self.products]
