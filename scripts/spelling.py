"""American spelling in siann and the papers (the user's rule, ~/.claude/CLAUDE.md "Documents"): the British and
Canadian forms that keep slipping in (grey, colour, behaviour, neighbour, centre, the -ise verbs, analyse, cancelled,
modelling) found with the American form to use. A word inside backticks, or an external name quoted or called (GitHub's
"cancelled" job conclusion and its cancelled() function), is left alone: code must spell another library's names as
it does. Used by python/tests/test_spelling.py over the tracked files and by a hook on every file written.

    python scripts/spelling.py FILE...          # each finding, file:line: word -> American; exit 1 if any
"""
import re
import sys
from pathlib import Path

_OUR = ("colo", "behavio", "neighbo", "favo", "hono", "labo", "flavo", "humo", "rumo", "vapo", "harbo", "armo",
        "endeavo", "savo", "odo", "vigo", "rigo")
_OUR_ENDINGS = ("ur", "urs", "ured", "uring", "urful", "urhood", "urhoods", "ural", "urally", "urite", "urites",
                "urable", "urless")
_RE = {"centre": "center", "metre": "meter", "litre": "liter", "fibre": "fiber", "calibre": "caliber",
       "theatre": "theater", "sombre": "somber", "spectre": "specter", "meagre": "meager"}
_ISE = ("organis", "normalis", "optimis", "initialis", "summaris", "recognis", "realis", "characteris", "categoris",
        "prioritis", "minimis", "maximis", "serialis", "deserialis", "parallelis", "vectoris", "finalis", "utilis",
        "visualis", "emphasis", "standardis", "specialis", "generalis", "materialis", "synchronis", "tokenis",
        "randomis", "quantis", "memoris", "criticis", "customis", "localis", "authoris", "regularis", "discretis")
_ISE_ENDINGS = ("e", "es", "ed", "ing", "ation", "ations", "er", "ers")
_LL = ("cancel", "travel", "model", "label", "signal", "level", "fuel", "total", "channel", "tunnel")
_OTHER = {"grey": "gray", "greys": "grays", "greyed": "grayed", "greying": "graying", "greyish": "grayish",
          "analyse": "analyze", "analysed": "analyzed", "analysing": "analyzing", "catalogue": "catalog",
          "catalogues": "catalogs", "programme": "program", "programmes": "programs", "licence": "license",
          "licences": "licenses", "defence": "defense", "offence": "offense", "pretence": "pretense",
          "artefact": "artifact", "artefacts": "artifacts", "practise": "practice", "practised": "practiced",
          "practising": "practicing", "whilst": "while", "aluminium": "aluminum", "sceptical": "skeptical",
          "counsellor": "counselor", "jewellery": "jewelry", "cheque": "check", "tyre": "tire", "mould": "mold"}


def _words() -> dict[str, str]:
    w = dict(_OTHER)
    for stem in _OUR:
        for end in _OUR_ENDINGS:
            w[stem + end] = stem + end[1:]                 # colour -> color
    for brit, amer in _RE.items():
        w[brit], w[brit + "s"] = amer, amer + "s"
    for stem in _ISE:
        for end in _ISE_ENDINGS:
            w[stem + end] = stem[:-1] + "z" + end          # normalise -> normalize
    w.pop("emphasise", None)                               # "emphasis" (the noun) is no -ise verb's stem
    for end in ("e", "es", "ed", "ing", "er", "ers"):
        w["emphasis" + end] = "emphasiz" + end
    w.pop("emphasiss", None)
    for stem in _LL:
        for end in ("led", "ling", "ler", "lers"):
            w[stem + end] = stem + end[1:]                 # cancelled -> canceled
    return w


WORDS = _words()
EXTERNAL = {"cancelled"}                                   # GitHub's spelling: its job conclusion, its cancelled()
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, WORDS), key=len, reverse=True)) + r")\b", re.IGNORECASE)
_CODE = re.compile(r"`[^`]*`")


def _american(word: str) -> str:
    amer = WORDS[word.lower()]
    return amer.capitalize() if word[:1].isupper() else amer


def find_line(line: str) -> list[tuple[str, str]]:
    """The British or Canadian words in one line, each with its American form."""
    spans = [m.span() for m in _CODE.finditer(line)]
    out = []
    for m in _PATTERN.finditer(line):
        if any(a <= m.start() < b for a, b in spans):
            continue                                       # inside backticks: a name, spelled as its owner does
        word, before, after = m.group(1), line[:m.start()], line[m.end():]
        if word.lower() in EXTERNAL and (after.startswith("()") or (before[-1:] in "\"'" and after[:1] in "\"'")):
            continue                                       # GitHub's own name, quoted or called
        out.append((word, _american(word)))
    return out


def find(text: str) -> list[tuple[int, str, str]]:
    """(line number, word, American form) for each finding in ``text``."""
    return [(n, w, a) for n, line in enumerate(text.splitlines(), 1) for w, a in find_line(line)]


# files whose text is measured output, a run's log, a citation or a lock file: kept as it is; and this checker and
# its test, which list the British forms on purpose
SKIP = re.compile(r"(^|/)(results|logs)/|\.(bib|lock|ipynb|npz|npy|hdf5|fvecs|png|pdf|svg|safetensors|cagra|siann)$"
                  r"|(^|/)(uv\.lock|Cargo\.lock)$|(^|/)scripts/spelling\.py$|(^|/)python/tests/test_spelling\.py$")


def check_file(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    return [f"{path}:{n}: {w} -> {a}" for n, w, a in find(text)]


def main() -> None:
    found = [line for name in sys.argv[1:] if not SKIP.search(name) for line in check_file(Path(name))]
    print("\n".join(found)) if found else None
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
