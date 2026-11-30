"""Read API keys from this repo's `.env` file, and ONLY from there.

Why not the process environment: the owner's shell may export keys for another project
(e.g. a `GOOGLE_API_KEY` for ledger-service). This repo uses keys made for it alone, so
they are read from the repo's own `.env` file and passed explicitly to each client. A key
exported in the shell is never used. `.env` is gitignored; `.env.example` lists the names.
"""

from pathlib import Path

from compliance_mapper import config

ENV_FILE = config.REPO_ROOT / ".env"


def parse_env_text(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines. Blank lines and lines starting with '#' are skipped.

    Surrounding spaces and one pair of matching quotes around the value are removed. No
    variable expansion, no 'export' prefix handling: the file is kept simple on purpose.
    """
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[name.strip()] = value
    return values


def read_key(name: str, path: Path = ENV_FILE) -> str:
    """Return the non-empty value of `name` from the .env file, or fail loudly.

    Never falls back to os.environ. The error names the variable, never a value.
    """
    if not path.exists():
        raise SystemExit(f"{path} not found; copy .env.example to .env and set {name}")
    value = parse_env_text(path.read_text(encoding="utf-8")).get(name, "")
    if not value:
        raise SystemExit(f"{name} is missing or empty in {path}")
    return value
