"""Build the root manuscript and publishable files using the report configuration."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--github",
        action="store_true",
        help="Include the repository link using the configured GitHub origin.",
    )
    args = parser.parse_args()
    report = Path(__file__).resolve().parent
    project = report.parent
    cache = project / ".quarto"
    cache.mkdir(exist_ok=True)

    command = ["quarto", "render"]
    if args.github:
        command.extend(["--profile", "github"])

    # Stage the manuscript inside the checkout so Quarto can resolve its Git origin.
    with TemporaryDirectory(prefix="manuscript-", dir=cache) as directory:
        stage = Path(directory)
        assets = stage / "report"
        assets.mkdir()
        for filename in ("_quarto.yml", "_quarto-github.yml"):
            shutil.copy2(report / filename, stage / filename)
        for filename in ("abstract.css", "references.bib"):
            shutil.copy2(report / filename, assets / filename)
        shutil.copy2(project / "index.qmd", stage / "index.qmd")
        shutil.copytree(project / "docs", stage / "docs")
        shutil.copytree(report / "figures", assets / "figures")
        subprocess.run(command, cwd=stage, check=True)

        build = stage / "site"
        html = (build / "index.html").read_text(encoding="utf-8")
        pdf_link = 'href="index.pdf"'
        if html.count(pdf_link) != 1:
            raise SystemExit("Expected one PDF link in the rendered manuscript.")
        html = html.replace(pdf_link, 'href="docs/banking77-report.pdf"')
        html = html.replace('content="index.pdf"', 'content="docs/banking77-report.pdf"')
        shutil.copy2(build / "index.pdf", project / "docs" / "banking77-report.pdf")
        shutil.copytree(build / "report" / "site_libs", report / "site_libs", dirs_exist_ok=True)
        (project / "index.html").write_text(html, encoding="utf-8")

    (project / ".nojekyll").touch()
    print("Prepared index.html and docs/banking77-report.pdf for GitHub Pages.")


if __name__ == "__main__":
    main()
