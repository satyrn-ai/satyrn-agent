from helper import normalize


def render(name: str) -> str:
    return f"Welcome, {normalize(name)}."
