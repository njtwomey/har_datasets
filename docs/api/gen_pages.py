"""Generate the site's pages from the package and the repository (run by mkdocs-gen-files on ``make site``).

* ``index.md``: the README, with links to repository files pointed at GitHub;
* ``changelog.md``: CHANGELOG.md;
* ``api/<subpackage>.md``: one page per subpackage of har_datasets, documenting its public names (``__all__``);
* ``SUMMARY.md``: the navigation.
"""

from __future__ import annotations

import re
from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PACKAGE = ROOT / "src" / "har_datasets"
REPOSITORY = "https://github.com/njtwomey/har_datasets/blob/main"
#: pages of docs/ in the navigation, in this order (others are appended)
DOC_PAGES = {"datasets.md": "Datasets", "activities.md": "Activities", "dataset_survey.md": "Dataset survey"}


def _link(match: re.Match[str]) -> str:
    """A README link as it must read from the site's index page."""
    text, target = match.group(1), match.group(2)
    if target.startswith(("http://", "https://", "#", "mailto:")):
        return match.group(0)
    path, _, anchor = target.partition("#")
    if path.startswith("docs/"):
        return f"[{text}]({path.removeprefix('docs/')}{'#' + anchor if anchor else ''})"
    if path == "CHANGELOG.md":
        return f"[{text}](changelog.md)"
    return f"[{text}]({REPOSITORY}/{target})"


def readme() -> str:
    """The README with every relative link pointing where it works on the site."""
    return re.sub(r"\[([^\]]*)\]\(([^)\s]+)\)", _link, (ROOT / "README.md").read_text(encoding="utf-8"))


def subpackages() -> list[str]:
    """Dotted names of har_datasets and its public subpackages."""
    names = []
    for init in sorted(PACKAGE.rglob("__init__.py")):
        parts = init.parent.relative_to(PACKAGE.parent).parts
        if not any(p.startswith("_") for p in parts):
            names.append(".".join(parts))
    return names


def _title(page: str) -> str:
    return DOC_PAGES.get(page) or page.removesuffix(".md").replace("_", " ").capitalize()


def main() -> None:
    """Write every generated page and the navigation."""
    with mkdocs_gen_files.open("index.md", "w") as f:
        f.write(readme())
    with mkdocs_gen_files.open("changelog.md", "w") as f:
        f.write((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    nav = ["* [Home](index.md)"]
    others = sorted(p.name for p in DOCS.glob("*.md") if p.name not in DOC_PAGES)
    nav += [f"* [{_title(page)}]({page})" for page in [*DOC_PAGES, *others] if (DOCS / page).exists()]
    nav.append("* [Changelog](changelog.md)")
    nav.append("* API reference")
    for name in subpackages():
        page = f"api/{name}.md"
        with mkdocs_gen_files.open(page, "w") as f:
            f.write(f"# {name}\n\n::: {name}\n")
        mkdocs_gen_files.set_edit_path(page, Path("src") / Path(*name.split(".")) / "__init__.py")
        nav.append(f"    * [{name.removeprefix('har_datasets.') or name}]({page})")
    with mkdocs_gen_files.open("SUMMARY.md", "w") as f:
        f.write("\n".join(nav) + "\n")


main()
