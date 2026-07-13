from pathlib import Path
import tomllib


def test_streamlit_theme_matches_light_dashboard_surface():
    config_path = Path(".streamlit/config.toml")

    assert config_path.is_file()
    theme = tomllib.loads(config_path.read_text(encoding="utf-8"))["theme"]
    assert theme["base"] == "light"
    assert theme["backgroundColor"] == "#F5F7FA"
    assert theme["secondaryBackgroundColor"] == "#FFFFFF"
    assert theme["textColor"] == "#182230"
