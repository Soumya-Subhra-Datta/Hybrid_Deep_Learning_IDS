"""Download Bootstrap into static/ and point templates/base.html at the local copy."""
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CDN = "https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist"

FILES = {
    "css/bootstrap.min.css": "href",
    "js/bootstrap.bundle.min.js": "src",
}

base = ROOT / "templates" / "base.html"
html = base.read_text(encoding="utf-8")

for path, attribute in FILES.items():
    # 1. Download the file
    target = ROOT / "static" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{CDN}/{path}", timeout=60) as response:
        target.write_bytes(response.read())
    print("Downloaded", target.relative_to(ROOT))

    # 2. Replace the CDN link with the local one
    local = f"{attribute}=\"{{{{ url_for('static', filename='{path}') }}}}\""
    name = re.escape(path.split("/")[-1])
    pattern = rf'{attribute}="https://[^"]*/{name}"'
    html, count = re.subn(pattern, lambda _: local, html)

    if count == 0 and local not in html:
        raise SystemExit(f"No Bootstrap link for {path} found in base.html")

base.write_text(html, encoding="utf-8")
print("base.html updated")
