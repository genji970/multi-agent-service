"""Policy prompts. Program semantics and rewards are defined in synthesis.py."""

PROPOSE = """Create a new Python list exercise about {kind}.
{feedback}
Propose exactly {size} different positive integers between 1 and 39.
Return only a JSON array, without explanation."""

SOLVE = """What does this Python program print?
{program}
Reply with only the integer. No explanation or code fences."""
