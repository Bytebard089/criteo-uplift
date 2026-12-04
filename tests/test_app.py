import json
import re
from pathlib import Path

ASSETS = Path(__file__).parents[1] / "app" / "assets"


def test_scripts_contain_nothing_the_sanitiser_would_delete():
    """DOMPurify drops a whole script if its text contains '<' followed by a letter or '/'."""
    for script in ASSETS.glob("*.js"):
        hits = re.findall(r"<[/\w]", script.read_text())
        assert not hits, f"{script.name} contains tag-like text {hits}; build elements with DOM calls instead"


def test_demo_data_has_what_the_app_reads():
    path = Path(__file__).parents[1] / "app" / "demo_data.json"
    if not path.exists():
        return  # created by scripts/evaluate.py
    demo = json.loads(path.read_text())
    for outcome in ("visit", "conversion"):
        res = demo["results"][outcome]
        assert len(res["crowd"]) == 600
        assert len(res["curves"]["shares"]) == len(res["curves"]["random_per_100k"]) == 100
        for model in demo["models"]:
            assert len(res["curves"][model]["budget_per_100k"]) == 100
