import time
from playwright.sync_api import sync_playwright

PAGES = [
    ("Dashboard", "dashboard_overview.png"),
    ("New Inspection", "new_inspection.png"),
    ("Inspection History", "inspection_history.png"),
    ("Analytics", "analytics.png"),
    ("Model Performance", "model_performance.png"),
    ("Settings", "settings.png"),
    ("About", "about.png"),
]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto("http://localhost:8501", timeout=30000)
    page.wait_for_timeout(3000)

    for label, fname in PAGES:
        try:
            el = page.get_by_text(label, exact=False).first
            el.click(timeout=5000)
            page.wait_for_timeout(1800)
        except Exception as e:
            print(f"Could not click {label}: {e}")
        page.screenshot(path=f"screenshots/{fname}", full_page=True)
        print(f"Captured {fname}")

    browser.close()
