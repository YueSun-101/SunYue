import base64
import io
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(font_path)
prop = fm.FontProperties(fname=font_path)
plt.rcParams["font.family"] = prop.get_name()
plt.rcParams["axes.unicode_minus"] = False

from .scraper import Product


class Visualizer:
    @staticmethod
    def price_distribution(products: List[Product]) -> str:
        platforms = {}
        for p in products:
            platforms.setdefault(p.platform, []).append(p.price)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = {"jd": "#e4393c", "taobao": "#ff5000", "pdd": "#e02e24"}
        for platform, prices in platforms.items():
            ax.hist(prices, bins=15, alpha=0.6, label=platform.upper(), color=colors.get(platform, "#333"))
        ax.set_xlabel("Price (CNY)")
        ax.set_ylabel("Count")
        ax.set_title("Price Distribution by Platform")
        ax.legend()
        return Visualizer._to_base64(fig)

    @staticmethod
    def price_trend(products: List[Product]) -> str:
        sorted_products = sorted(products, key=lambda x: x.price)
        prices = [p.price for p in sorted_products]
        indices = list(range(len(prices)))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(indices, prices, marker="o", linestyle="-", color="#2196F3")
        ax.fill_between(indices, prices, alpha=0.3, color="#2196F3")
        ax.set_xlabel("Product Index (sorted by price)")
        ax.set_ylabel("Price (CNY)")
        ax.set_title("Price Trend (Low to High)")
        return Visualizer._to_base64(fig)

    @staticmethod
    def platform_comparison(products: List[Product]) -> str:
        stats = {}
        for p in products:
            stats.setdefault(p.platform, []).append(p.price)
        platforms = list(stats.keys())
        avg_prices = [sum(v)/len(v) for v in stats.values()]
        counts = [len(v) for v in stats.values()]
        fig, ax1 = plt.subplots(figsize=(8, 5))
        color = "#2196F3"
        ax1.bar(platforms, avg_prices, color=color, alpha=0.7, label="Avg Price")
        ax1.set_xlabel("Platform")
        ax1.set_ylabel("Average Price (CNY)", color=color)
        ax1.tick_params(axis="y", labelcolor=color)
        ax2 = ax1.twinx()
        color = "#FF9800"
        ax2.plot(platforms, counts, color=color, marker="o", label="Count")
        ax2.set_ylabel("Product Count", color=color)
        ax2.tick_params(axis="y", labelcolor=color)
        fig.tight_layout()
        fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.95))
        fig.suptitle("Platform Comparison")
        return Visualizer._to_base64(fig)

    @staticmethod
    def value_score_chart(products: List[Product]) -> str:
        scored = [p for p in products if "value_score" in p.raw_data]
        scored.sort(key=lambda x: x.raw_data["value_score"], reverse=True)
        top = scored[:10]
        names = [p.name[:15] + "..." if len(p.name) > 15 else p.name for p in top]
        scores = [p.raw_data["value_score"] for p in top]
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(names[::-1], scores[::-1], color="#4CAF50")
        ax.set_xlabel("Value Score")
        ax.set_title("Top 10 Best Value Products")
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, f"{width:.1f}", va="center")
        return Visualizer._to_base64(fig)

    @staticmethod
    def _to_base64(fig) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{img_base64}"
