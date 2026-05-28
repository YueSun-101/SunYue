import asyncio
import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from core import DataProcessor, MockScraper, Visualizer

app = Flask(__name__, template_folder="templates", static_folder="static")

EXAMPLE_KEYWORD = "手机"


def ensure_example():
    output_dir = Path("output")
    example_json = output_dir / f"{EXAMPLE_KEYWORD}_products.json"
    if example_json.exists():
        return
    asyncio.run(generate_example(EXAMPLE_KEYWORD, output_dir))


async def generate_example(keyword: str, output_dir: Path):
    scraper = MockScraper()
    products = await scraper.search(keyword, pages=1)
    processor = DataProcessor(products)
    processor.deduplicate().sort_by_price().add_value_score()
    save_example(processor, output_dir, keyword)


def save_example(processor: DataProcessor, output_dir: Path, keyword: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{keyword}_products.json"
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(processor.to_dicts(), f, ensure_ascii=False, indent=2)

    images = {
        "price_distribution": Visualizer.price_distribution(processor.products),
        "price_trend": Visualizer.price_trend(processor.products),
        "platform_comparison": Visualizer.platform_comparison(processor.products),
        "value_score": Visualizer.value_score_chart(processor.products),
    }
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    for name, b64 in images.items():
        if b64.startswith("data:image/png;base64,"):
            b64 = b64.split(",", 1)[1]
        img_path = charts_dir / f"{keyword}_{name}.png"
        with open(img_path, "wb") as f:
            import base64
            f.write(base64.b64decode(b64))

    report_path = output_dir / f"{keyword}_report.html"
    generate_html_report(processor, keyword, images, report_path)


def generate_html_report(processor, keyword, images, path: Path):
    best = processor.get_best_value(5)
    rows = ""
    for p in processor.products:
        value = p.raw_data.get("value_score", "N/A")
        rows += f"""
        <tr>
            <td>{p.name}</td>
            <td>{p.platform.upper()}</td>
            <td>¥{p.price}</td>
            <td>{p.sales}</td>
            <td>{p.shop_rating}</td>
            <td>{value}</td>
            <td><a href="{p.url}" target="_blank">链接</a></td>
        </tr>
        """
    best_rows = ""
    for p in best:
        best_rows += f"""
        <tr>
            <td>{p.name}</td>
            <td>{p.platform.upper()}</td>
            <td>¥{p.price}</td>
            <td>{p.raw_data.get('value_score', 'N/A')}</td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{keyword} - 价格采集报告</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
h1, h2 {{ color: #333; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 40px; }}
th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
th {{ background: #2196F3; color: #fff; }}
img {{ max-width: 100%; margin: 20px 0; border: 1px solid #ddd; }}
.container {{ max-width: 1200px; margin: 0 auto; background: #fff; padding: 30px; border-radius: 8px; }}
.best {{ background: #e8f5e9; }}
</style>
</head>
<body>
<div class="container">
<h1>「{keyword}」价格采集报告</h1>
<p>共采集 {len(processor.products)} 条商品数据</p>

<h2>性价比推荐 TOP5</h2>
<table class="best">
<tr><th>商品名称</th><th>平台</th><th>价格</th><th>性价比得分</th></tr>
{best_rows}
</table>

<h2>价格分布</h2>
<img src="{images['price_distribution']}" alt="price_distribution">

<h2>价格趋势</h2>
<img src="{images['price_trend']}" alt="price_trend">

<h2>平台对比</h2>
<img src="{images['platform_comparison']}" alt="platform_comparison">

<h2>性价比排行</h2>
<img src="{images['value_score']}" alt="value_score">

<h2>全部商品列表</h2>
<table>
<tr><th>名称</th><th>平台</th><th>价格</th><th>销量</th><th>评分</th><th>性价比</th><th>链接</th></tr>
{rows}
</table>
</div>
</body>
</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/example")
def example():
    ensure_example()
    data_path = Path("output") / f"{EXAMPLE_KEYWORD}_products.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify({"keyword": EXAMPLE_KEYWORD, "products": data})


@app.route("/api/search", methods=["POST"])
def search():
    payload = request.get_json(force=True)
    keyword = payload.get("keyword", "").strip()
    if not keyword:
        return jsonify({"error": "关键词不能为空"}), 400

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        scraper = MockScraper()
        products = loop.run_until_complete(scraper.search(keyword, pages=1))
    finally:
        loop.close()

    processor = DataProcessor(products)
    processor.deduplicate().sort_by_price().add_value_score()

    output_dir = Path("output")
    save_example(processor, output_dir, keyword)

    return jsonify({
        "keyword": keyword,
        "count": len(processor.products),
        "products": processor.to_dicts(),
        "best_value": [{
            "name": p.name,
            "platform": p.platform,
            "price": p.price,
            "value_score": p.raw_data.get("value_score"),
        } for p in processor.get_best_value(5)],
        "charts": {
            "price_distribution": Visualizer.price_distribution(processor.products),
            "price_trend": Visualizer.price_trend(processor.products),
            "platform_comparison": Visualizer.platform_comparison(processor.products),
            "value_score": Visualizer.value_score_chart(processor.products),
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
