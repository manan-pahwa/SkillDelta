import pytest

from skilldelta_norm.text import base_form, clean, is_compound, keys, squash


def test_clean_casefolds_and_trims():
    assert clean("  React.JS  ") == "react.js"
    assert clean("JavaScript") == "javascript"


def test_clean_preserves_operator_chars():
    # The classic normalization bug: never collapse C++ / C# / F# down to "c"/"f".
    assert clean("C++") == "c++"
    assert clean("C#") == "c#"
    assert clean("F#") == "f#"


def test_squash_collapses_internal_separators():
    for variant in ("node.js", "node js", "node-js", "Node.JS", "node_js"):
        assert squash(variant) == "nodejs"


def test_squash_keeps_operator_chars():
    assert squash("C++") == "c++"
    assert squash("C#") == "c#"


def test_keys_returns_clean_and_squash():
    assert keys("React.js") == ("react.js", "reactjs")


def test_empty_and_none():
    assert clean(None) == ""
    assert squash("") == ""
    assert keys(None) == ("", "")


# --- base_form: strip surface qualifiers that don't change skill identity (T2) --------------

@pytest.mark.parametrize("raw,expected", [
    ("Python (advanced)", "Python"),          # trailing parenthetical
    ("SQL (intermediate)", "SQL"),
    ("React 18", "React"),                    # trailing version
    ("Python 3.11", "Python"),
    ("Node.js 20", "Node.js"),                # version after a dotted name
    ("Technical Skills: Python", "Python"),   # leading section label
    ("Languages: Java", "Java"),
])
def test_base_form_strips_qualifiers(raw, expected):
    assert base_form(raw) == expected


def test_base_form_leaves_plain_names_untouched():
    for s in ("JavaScript", "C++", "Node.js", "scikit-learn"):
        assert base_form(s) == s


def test_base_form_does_not_split_compounds():
    # Splitting a multi-skill compound is the extraction layer's job, not base_form's (D23).
    assert base_form("HTML/CSS") == "HTML/CSS"


# --- is_compound: '/'-joined multi-skill strings (T2 / D23) ---------------------------------

@pytest.mark.parametrize("raw", ["HTML/CSS", "JavaScript/TypeScript",
                                 "AWS/GCP/Azure", "CI/CD", "TCP/IP"])
def test_is_compound_true(raw):
    assert is_compound(raw) is True


@pytest.mark.parametrize("raw", ["JavaScript", "Node.js", "C++", "scikit-learn",
                                 "use spreadsheets software", "", None])
def test_is_compound_false(raw):
    assert is_compound(raw) is False
