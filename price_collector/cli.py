import argparse
import asyncio
import json
import sys
from pathlib import Path

from core import DataProcessor, MockScraper, Visualizer


async def run_collection(keyword: str, pages: int, use_mock: bool):
    if use_mock:
        scrapers = [MockScraper()]
    else:
        from core import JDScraper, TaoBaoScraper, PDDScraper
        scrapers = [JDScraper(), TaoBaoScraper(), PDDScraper()]

    all_products = []
    for scraper in scrapers:
        try:
            products = await scraper.search(keyword, pages=pages)
            all_products.extend(products)
        except Exception as e:
            print(f"[{scraper.PLATFORM}] Error: {e}", file=sys.stderr)

    processor = DataProcessor(all_products)
    processor.deduplicate().sort_by_price().add_value_score()
    return processor


def save_results(processor: DataProcessor, output_dir: Path, keyword: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{keyword}_products.json"
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(processor.to_dicts(), f, ensure_ascii=False, indent=2)

    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    images = {
        "price_distribution": Visualizer.price_distribution(processor.products),
        "price_trend": Visualizer.price_trend(processor.products),
        "platform_comparison": Visualizer.platform_comparison(processor.products),
        "value_score": Visualizer.value_score_chart(processor.products),
    }

    for name, b64 in images.items():
        if b64.startswith("data:image/png;base64,"):
            b64 = b64.split(",", 1)[1]
        img_path = charts_dir / f"{keyword}_{name}.png"
        with open(img_path, "wb") as f:
            import base64
            f.write(base64.b64decode(b64))

    report_path = output_dir / f"{keyword}_report.html"
    generate_html_report(processor, keyword, images, report_path)
    return data_path, report_path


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


def main():
    parser = argparse.ArgumentParser(description="电商商品价格自动化采集与对比工具")
    parser.add_argument("keyword", help="搜索关键词")
    parser.add_argument("--pages", type=int, default=1, help="每个平台采集页数")
    parser.add_argument("--mock", action="store_true", help="使用模拟数据（无需真实爬取）")
    parser.add_argument("--output", type=str, default="output", help="输出目录")
    args = parser.parse_args()

    processor = asyncio.run(run_collection(args.keyword, args.pages, args.mock))
    data_path, report_path = save_results(processor, Path(args.output), args.keyword)

    print(f"采集完成！共 {len(processor.products)} 条数据")
    print(f"JSON 数据: {data_path}")
    print(f"HTML 报告: {report_path}")

    best = processor.get_best_value(5)
    print("\n性价比推荐 TOP5:")
    for i, p in enumerate(best, 1):
        print(f"{i}. [{p.platform.upper()}] {p.name} - ¥{p.price} (得分: {p.raw_data.get('value_score', 'N/A')})")


if __name__ == "__main__":
    main()
