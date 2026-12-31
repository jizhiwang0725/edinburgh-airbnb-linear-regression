from pathlib import Path 
import yaml 

# ==============================================
# Default Paths 
# ==============================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# ==============================================
# Convert Configuration to Python Dictionaries 
# ==============================================
def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load YAML configuration file into a Python dictionary.

    Args:
        path: Path to the YAML config file. Defaults to configs/config.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)