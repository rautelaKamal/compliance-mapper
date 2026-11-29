"""Types shared between the search implementations and the eval runner.

Kept in one tiny module so the SQL search, the numpy reference search and the runner all
agree on the exact search signature from docs/CONTRACTS.md section 4.
"""

from collections.abc import Callable

# search(query_text, k, exclude_standard) -> [(cre_id, score), ...], best first.
SearchFn = Callable[[str, int, str], list[tuple[str, float]]]
