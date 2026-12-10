"""Label sanity checks (issue C8): every label must point at exactly one real file."""


def validate_queries(queries: list[dict], available_files) -> list[str]:
    available = set(available_files)
    problems = []
    seen_queries = set()
    for i, q in enumerate(queries, 1):
        name = f"query #{i}"
        text = q.get("query")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{name}: missing query text")
        elif text.strip().lower() in seen_queries:
            problems.append(f"{name}: duplicate query {text!r}")
        else:
            seen_queries.add(text.strip().lower())
        files = q.get("relevant_files")
        if not isinstance(files, list) or not files:
            problems.append(f"{name}: needs a non-empty 'relevant_files' list")
            continue
        if len(set(files)) != len(files):
            problems.append(f"{name}: duplicate entries in relevant_files")
        for f in files:
            if f not in available:
                problems.append(f"{name}: label {f!r} matches no indexed file")
    return problems
