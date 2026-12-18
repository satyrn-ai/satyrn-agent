from helper import normalize
from main import render

assert normalize("  pi ") == "Pi"
assert normalize("  mellum ") == "Mellum"
assert render("  pi ") == "Hello, Pi!"
assert render("  mellum ") == "Hello, Mellum!"
