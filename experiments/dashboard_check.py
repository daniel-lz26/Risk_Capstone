"""
SentinX - browser check of the dashboard in Chrome (Playwright).

Clicks through the dashboard the way a user would: picks countries from the search list, the Country view list and the
ranking, runs the what-if simulator with changed, unchanged, empty and missing values, and fakes server errors.

Needs the API running first (from the repo root, in a separate terminal):
    .venv\\Scripts\\python -m uvicorn api.main:app

Then:
    .venv\\Scripts\\python -m pip install playwright
    .venv\\Scripts\\python -m playwright install chrome
    .venv\\Scripts\\python experiments/dashboard_check.py            (add --headed to watch it run)

Not part of pytest, because it needs a browser and a running server. Exits with code 1 if any check fails.
"""

import argparse
import sys

from playwright.sync_api import Page, sync_playwright

TIMEOUT_MS = 15_000
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def open_dashboard(page: Page, url: str) -> None:
    page.goto(url)
    page.wait_for_selector("#rank tbody tr", state="attached", timeout=TIMEOUT_MS)  # rows appear once /heatmap, /countries, /metrics load
    page.wait_for_function("document.querySelector('#c-name').textContent.trim() !== ''", timeout=TIMEOUT_MS)


def country_name(page: Page) -> str:
    return page.locator("#c-name").inner_text().strip()


def kpi_score(page: Page) -> float:
    return float(page.locator("#kpis [data-count]").first.get_attribute("data-count"))


def wait_for_country(page: Page, name: str) -> None:
    page.wait_for_function(f"document.querySelector('#c-name').textContent.trim() === {name!r}", timeout=TIMEOUT_MS)


def search_and_pick(page: Page, text: str, use_enter: bool = False) -> None:
    page.fill("#q", text)
    page.wait_for_selector("#results li[data-i]", state="attached", timeout=TIMEOUT_MS)
    if use_enter:
        page.press("#q", "Enter")
    else:
        page.dispatch_event("#results li[data-i='0']", "mousedown")


def slide(page: Page, feature: str, value: float) -> None:
    """Move a simulator slider and release it, like a user dragging it."""
    page.locator(f"#sim-{feature}").evaluate("(el, v) => { el.value = v; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }", value)


def run_scenario(page: Page) -> None:
    """Click Run scenario and wait for the score to come back."""
    with page.expect_response("**/simulate"):
        page.click("#sim-run")


def sim_status(page: Page, expected: str) -> str:
    """Wait until the simulator status contains `expected` and return it."""
    page.wait_for_function(f"document.querySelector('#s-status').textContent.includes({expected!r})", timeout=TIMEOUT_MS)
    return page.locator("#s-status").inner_text()


def sim_score(page: Page) -> float:
    return float(page.locator("#s-sim [data-count]").get_attribute("data-count"))


def base_value(page: Page, feature: str) -> str:
    return page.locator(f"#sim-{feature}").get_attribute("data-base")


def go_to(page: Page, view: str) -> None:
    page.click(f"#nav a[data-view='{view}']")
    page.wait_for_selector(f"#v-{view}.active", timeout=TIMEOUT_MS)


def run(url: str, headed: bool, plotly_file: str | None) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=not headed)

        def new_page() -> Page:
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.set_default_timeout(TIMEOUT_MS)
            if plotly_file:  # only for machines that can't reach the chart library's CDN
                page.route("**/plotly*.min.js", lambda route: route.fulfill(path=plotly_file, content_type="application/javascript"))
            return page

        # ---------- page load ----------
        page = new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        open_dashboard(page, url)
        rows = page.locator("#rank tbody tr").count()
        check("Ranking lists every forecast country", rows == 168, f"{rows} rows")
        stats = page.locator("#stats").inner_text()
        check("Overview shows countries on alert", "/ 168" in stats, stats.replace("\n", " "))
        check("Alert threshold shown as 28.7", "Alert at 28.7" in page.locator("#thr").inner_text())
        check("Map is drawn", page.locator("#map.js-plotly-plot").count() == 1)
        land = page.evaluate("document.getElementById('map').layout.geo.landcolor")
        check("Map: countries without a forecast are grey", land == "#555555", land)

        # ---------- country list (sidebar search) ----------
        search_and_pick(page, "Bolivia")
        wait_for_country(page, "Bolivia")
        check("Search list: picking Bolivia opens its country view", page.locator("#v-country.active").count() == 1)
        check("Bolivia shows score 79.2", kpi_score(page) == 79.2, str(kpi_score(page)))
        check("Bolivia score trend chart is drawn", page.locator("#trend-score .scatterlayer .trace").count() >= 1)
        check("Bolivia inflation trend chart is drawn", page.locator("#trend-inflation .scatterlayer .trace").count() >= 1)

        search_and_pick(page, "lka", use_enter=True)
        wait_for_country(page, "Sri Lanka")
        check("Search list: ISO code + Enter picks Sri Lanka", country_name(page) == "Sri Lanka")

        # ---------- country list (Country view) ----------
        options = page.locator("#c-pick option").count()
        check("Country view list has every forecast country", options == 168, f"{options} options")
        check("Country view list shows the selected country", page.locator("#c-pick").input_value() == "LKA")
        page.select_option("#c-pick", "BOL")
        wait_for_country(page, "Bolivia")
        check("Country view list: picking Bolivia opens it", country_name(page) == "Bolivia")

        page.fill("#q", "zzzz")
        check("Search list: no match message", "No match" in page.locator("#results").inner_text())
        page.fill("#q", "")

        # ---------- ranking ----------
        go_to(page, "ranking")
        first = page.locator("#rank tbody tr").first
        first_name = first.locator("td").nth(1).inner_text()
        first.click()
        wait_for_country(page, first_name)
        check("Ranking: clicking the top row opens that country", first_name == "Yemen", first_name)

        go_to(page, "ranking")
        page.fill("#filter", "venez")
        filtered = page.locator("#rank tbody tr")
        check("Ranking: filter narrows the list", filtered.count() == 1, f"{filtered.count()} rows")
        filtered.first.click()
        wait_for_country(page, "Venezuela")
        check("Ranking: clicking a filtered row opens Venezuela", country_name(page) == "Venezuela")
        page.locator("#filter").evaluate("el => { el.value = ''; }")  # view is hidden now, so clear it directly

        # ---------- drivers panel ----------
        go_to(page, "drivers")
        check("Score drivers panel shows the selected country", page.locator("#d-title").inner_text() == "Venezuela")
        bars = page.locator("#drivers .bars .point").count()
        check("Score drivers chart shows the five strongest factors", bars == 5, f"{bars} bars")
        colors = page.evaluate("document.getElementById('drivers').data[0].marker.color")
        check("Score drivers: bars are red (raise) or blue (lower)", set(colors) <= {"#ff4d3d", "#4c8dff"}, str(set(colors)))

        # ---------- simulator: changed value ----------
        search_and_pick(page, "Bolivia")
        wait_for_country(page, "Bolivia")
        go_to(page, "simulator")
        slide(page, "inflation", 5)
        status = sim_status(page, "moved")
        check("Simulator (moved): nothing is scored until Run scenario", sim_score(page) == 79.2, str(sim_score(page)))
        run_scenario(page)
        status = sim_status(page, "changed")
        check("Simulator (changed): Bolivia inflation 19.5 -> 5 gives 21.7", sim_score(page) == 21.7, f"{sim_score(page)}, {status}")
        check("Simulator (changed): status says 1 indicator changed", "1 indicator changed" in status, status)

        # ---------- simulator: Reset ----------
        page.click("#sim-reset")
        status = sim_status(page, "No changes yet")
        check("Simulator (reset): back to the published score 79.2", sim_score(page) == 79.2, str(sim_score(page)))

        # ---------- simulator: empty scenario (nothing changed) ----------
        requests: list[str] = []  # Reset just re-drew the sliders, so none are touched
        page.on("request", lambda r: requests.append(r.url) if r.url.endswith("/simulate") else None)
        page.click("#sim-run")  # Run scenario without moving anything
        page.wait_for_timeout(500)
        check("Simulator (empty): no request is sent when nothing changed", not requests, f"{len(requests)} requests")
        check("Simulator (empty): status stays 'No changes yet'", "No changes yet" in page.locator("#s-status").inner_text())

        # ---------- simulator: unchanged value (moved, then put back) ----------
        # sliders snap to 0.1 steps, so "back" can be a hair off the stored value (-1.6 vs -1.582); the score must not move
        base = float(base_value(page, "gdp_growth"))
        slide(page, "gdp_growth", base + 3)
        run_scenario(page)
        slide(page, "gdp_growth", base)
        run_scenario(page)
        page.wait_for_timeout(300)
        check("Simulator (unchanged): moving a slider back keeps score 79.2", sim_score(page) == 79.2, str(sim_score(page)))

        # ---------- simulator: missing value (indicator with no data) ----------
        search_and_pick(page, "Sri Lanka")
        wait_for_country(page, "Sri Lanka")
        go_to(page, "simulator")
        row = page.locator("#row-gov_debt")
        check("Simulator (missing): Sri Lanka gov debt shows 'no data'", "nodata" in row.get_attribute("class") and "no data" in row.inner_text())
        slide(page, "gov_debt", 120)
        run_scenario(page)
        status = sim_status(page, "changed")
        check("Simulator (missing): filling a missing value is scored", "1 indicator changed" in status, status)

        if plotly_file:  # offline run: the map outlines also come from a CDN, so ignore that one failure
            errors = [e for e in errors if "topojson" not in e]
        check("No JavaScript errors on the page", not errors, "; ".join(errors[:3]))
        page.close()

        # ---------- server errors ----------
        page = new_page()
        page.route("**/heatmap*", lambda route: route.fulfill(status=500, body="server error"))
        page.goto(url)
        err = page.locator(".err").first
        err.wait_for(timeout=TIMEOUT_MS)
        check("Server error on load: shows 'Could not reach the SentinX API'", "Could not reach the SentinX API" in err.inner_text())
        page.close()

        page = new_page()
        page.route("**/simulate", lambda route: route.fulfill(status=500, body="server error"))
        open_dashboard(page, url)
        go_to(page, "simulator")
        slide(page, "inflation", 5)
        page.click("#sim-run")
        status = sim_status(page, "could not be scored")
        check("Server error on simulate: shows 'could not be scored (500)'", "(500)" in status, status)
        page.close()

        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000/dashboard/")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--plotly-file", help="local plotly.min.js to use if the CDN is blocked")
    args = ap.parse_args()
    run(args.url, args.headed, args.plotly_file)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
