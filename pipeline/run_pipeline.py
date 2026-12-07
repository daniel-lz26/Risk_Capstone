"""
SentinX - run the full data pipeline: ACLED (worldwide) -> World Bank -> governance/food/finance -> merge.

Usage (from repo root):
    python pipeline/download_acled_hdx.py   # once, ~370 MB
    python pipeline/run_pipeline.py
"""
import acled_global
import extra_indicators
import merge
import worldbank


def main() -> None:
    for title, step in [("1/4 ACLED", acled_global), ("2/4 World Bank", worldbank),
                        ("3/4 Governance, food, finance", extra_indicators), ("4/4 Merge", merge)]:
        print(f"\n=== {title} ===")
        step.main()


if __name__ == "__main__":
    main()
