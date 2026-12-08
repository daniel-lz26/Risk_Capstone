"""
SentinX - run the full data pipeline: World Bank -> governance/food/finance -> merge.

Usage (from repo root):
    python pipeline/run_pipeline.py
"""
import extra_indicators
import merge
import worldbank


def main() -> None:
    for title, step in [("1/3 World Bank", worldbank),
                        ("2/3 Governance, food, finance", extra_indicators), ("3/3 Merge", merge)]:
        print(f"\n=== {title} ===")
        step.main()


if __name__ == "__main__":
    main()
