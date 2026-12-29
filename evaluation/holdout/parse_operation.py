"""Parser from api/app/services/neural.py for offline analysis without PyTorch."""

def parse(text):
    """Preserve the model decision verbatim. No repair, command matching or default route."""
    import json

    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not (
        isinstance(values, list)
        and 1 <= len(values) <= 5
        and all(isinstance(s, str) and s.strip() for s in values)
    ):
        return None
    return {"operation": values[0], "arguments": values[1:]}
