"""Apply pending SQL migrations to the database at config.database_url().

Usage: uv run python -m scripts.migrate
"""

from compliance_mapper.config import database_url
from compliance_mapper.db import apply_migrations, connect


def main() -> None:
    """Apply every migration not yet recorded and say which ones ran."""
    with connect() as conn:
        applied = apply_migrations(conn)
    target = database_url().rsplit("@", 1)[-1]  # never print the password
    if applied:
        print(f"applied {len(applied)} migration(s) to {target}: {', '.join(applied)}")
    else:
        print(f"database {target} is up to date, nothing to apply")


if __name__ == "__main__":
    main()
