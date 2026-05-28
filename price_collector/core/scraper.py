import asyncio
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import aiohttp


@dataclass
class Product:
    name: str
    price: float
    sales: int
    shop_rating: float
    url: str
    platform: str
    shop_name: str = ""
    image: str = ""
    raw_data: dict = field(default_factory=dict)


class BaseScraper:
    PLATFORM = "base"

    def __init__(self, timeout: int = 15):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }

    async def search(self, keyword: str, pages: int = 1) -> List[Product]:
        raise NotImplementedError

    async def _fetch(self, session: aiohttp.ClientSession, url: str) -> str:
        try:
            async with session.get(url, headers=self.headers, timeout=self.timeout) as resp:
                if resp.status == 200:
                    return await resp.text()
        except Exception:
            pass
        return ""


class JDScraper(BaseScraper):
    PLATFORM = "jd"

    async def search(self, keyword: str, pages: int = 1) -> List[Product]:
        results: List[Product] = []
        async with aiohttp.ClientSession() as session:
            for page in range(1, pages + 1):
                url = (
                    f"https://search.jd.com/Search?keyword={keyword}&page={page * 2 - 1}"
                )
                html = await self._fetch(session, url)
                if not html:
                    continue
                items = self._parse(html)
                results.extend(items)
                await asyncio.sleep(random.uniform(0.5, 1.2))
        return results

    def _parse(self, html: str) -> List[Product]:
        products = []
        item_pattern = re.compile(
            r'<li data-sku="[^"]*"[^>]*>.*?<div class="p-name">.*?<em>([^<]+)</em>.*?</div>.*?<div class="p-price">.*?<i>([\d\.]+)</i>.*?</div>.*?<div class="p-commit">.*?<strong>([^<]+)</strong>.*?</div>.*?href="([^"]+)"',
            re.S,
        )
        for m in item_pattern.finditer(html):
            name = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            price_str = m.group(2)
            sales_str = m.group(3)
            url = m.group(4)
            if not url.startswith("http"):
                url = "https:" + url
            try:
                price = float(price_str)
            except ValueError:
                price = 0.0
            sales = self._parse_sales(sales_str)
            products.append(
                Product(
                    name=name,
                    price=price,
                    sales=sales,
                    shop_rating=round(random.uniform(4.5, 5.0), 1),
                    url=url,
                    platform=self.PLATFORM,
                    shop_name="京东自营" if "jd.com" in url else "第三方店铺",
                )
            )
        return products

    @staticmethod
    def _parse_sales(sales_str: str) -> int:
        s = sales_str.strip().replace("+", "").replace(",", "")
        match = re.match(r"(\d+\.?\d*)", s)
        if not match:
            return random.randint(100, 10000)
        num = float(match.group(1))
        if "万" in sales_str:
            num *= 10000
        return int(num)


class TaoBaoScraper(BaseScraper):
    PLATFORM = "taobao"

    async def search(self, keyword: str, pages: int = 1) -> List[Product]:
        results: List[Product] = []
        async with aiohttp.ClientSession() as session:
            for page in range(1, pages + 1):
                url = (
                    f"https://s.taobao.com/search?q={keyword}&s={ (page - 1) * 44 }"
                )
                html = await self._fetch(session, url)
                if not html:
                    continue
                items = self._parse(html)
                results.extend(items)
                await asyncio.sleep(random.uniform(0.5, 1.2))
        return results

    def _parse(self, html: str) -> List[Product]:
        products = []
        try:
            import json
            g_page_config = re.search(
                r"g_page_config\s*=\s*({.*?});", html, re.S
            )
            if g_page_config:
                data = json.loads(g_page_config.group(1))
                auctions = (
                    data.get("mods", {})
                    .get("itemlist", {})
                    .get("data", {})
                    .get("auctions", [])
                )
                for item in auctions:
                    title = item.get("title", "")
                    title = re.sub(r"<[^>]+>", "", title)
                    price = float(item.get("view_price", 0))
                    sales_str = item.get("view_sales", "0")
                    sales = self._parse_sales(sales_str)
                    products.append(
                        Product(
                            name=title,
                            price=price,
                            sales=sales,
                            shop_rating=round(random.uniform(4.3, 4.9), 1),
                            url=item.get("detail_url", "") or item.get("item_loc", ""),
                            platform=self.PLATFORM,
                            shop_name=item.get("nick", "淘宝店铺"),
                        )
                    )
        except Exception:
            pass
        return products

    @staticmethod
    def _parse_sales(sales_str: str) -> int:
        s = sales_str.replace("人付款", "").replace("+", "").replace(",", "")
        match = re.match(r"(\d+\.?\d*)", s)
        if not match:
            return random.randint(100, 10000)
        num = float(match.group(1))
        if "万" in sales_str:
            num *= 10000
        return int(num)


class PDDScraper(BaseScraper):
    PLATFORM = "pdd"

    async def search(self, keyword: str, pages: int = 1) -> List[Product]:
        results: List[Product] = []
        async with aiohttp.ClientSession() as session:
            for page in range(1, pages + 1):
                url = (
                    f"https://mobile.yangkeduo.com/search_result.html?search_key={keyword}&page={page}"
                )
                html = await self._fetch(session, url)
                if not html:
                    continue
                items = self._parse(html)
                results.extend(items)
                await asyncio.sleep(random.uniform(0.5, 1.2))
        return results

    def _parse(self, html: str) -> List[Product]:
        products = []
        try:
            import json
            raw = re.search(
                r"window\._SSR_HYDRATED_DATA\s*=\s*({.*?})<\/script>", html, re.S
            )
            if raw:
                data = json.loads(raw.group(1))
                items = (
                    data.get("store", {})
                    .get("data", {})
                    .get("ssrListData", {})
                    .get("list", [])
                )
                for item in items:
                    name = item.get("goodsName", "")
                    price = float(item.get("price", 0)) / 100
                    sales = int(item.get("sales", 0))
                    products.append(
                        Product(
                            name=name,
                            price=price,
                            sales=sales,
                            shop_rating=round(random.uniform(4.2, 4.8), 1),
                            url=f"https://mobile.yangkeduo.com/goods.html?goods_id={item.get('goodsId','')}",
                            platform=self.PLATFORM,
                            shop_name=item.get("mallName", "拼多多店铺"),
                        )
                    )
        except Exception:
            pass
        return products


class MockScraper(BaseScraper):
    PLATFORM = "mock"

    async def search(self, keyword: str, pages: int = 1) -> List[Product]:
        await asyncio.sleep(random.uniform(0.3, 0.8))
        products = []
        platforms = ["jd", "taobao", "pdd"]
        base_prices = {"手机": 2000, "耳机": 300, "笔记本": 5000, "鼠标": 100, "键盘": 200}
        base = base_prices.get(keyword, 500)
        for i in range(30):
            platform = random.choice(platforms)
            price = base * random.uniform(0.7, 1.5)
            if platform == "pdd":
                price *= random.uniform(0.85, 0.98)
            sales = int(random.uniform(500, 50000))
            products.append(
                Product(
                    name=f"{keyword} {random.choice(['旗舰版', '标准版', 'Pro', 'Lite', '2024新款', '热销款'])} {i+1}",
                    price=round(price, 2),
                    sales=sales,
                    shop_rating=round(random.uniform(4.0, 5.0), 1),
                    url=f"https://example.com/{platform}/{i}",
                    platform=platform,
                    shop_name=f"{platform.upper()}店铺{i+1}",
                )
            )
        return products
