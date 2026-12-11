"""Render the one-page Spark report from a verified split and the recorded Spark runs."""
import argparse
import json
from pathlib import Path

from reportlab import __file__ as reportlab_path
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


def render(olap, lock, audit, output):
    if (lock["rows"] != olap["rows"] or audit["splits"] !=
            {name: row["rows"] for name, row in lock["splits"].items()}):
        raise ValueError("Spark and split evidence disagree.")
    fonts = Path(reportlab_path).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Body", fonts / "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("Bold", fonts / "VeraBd.ttf"))
    pdf = canvas.Canvas(str(output), pagesize=(612, 792), invariant=True)
    pdf.setTitle("Banking77 | Expanded data and split audit")
    pdf.setFillGray(0)
    pdf.setStrokeGray(0)

    def line(y):
        pdf.setLineWidth(.5)
        pdf.line(42, y, 570, y)

    def label(x, y, text, size=10.4, bold=False, right=False):
        pdf.setFont("Bold" if bold else "Body", size)
        draw = pdf.drawRightString if right else pdf.drawString
        draw(x, y, text)

    def paragraph(y, text, x=42, width=528, size=10.0):
        for row in simpleSplit(text, "Body", size, width):
            label(x, y, row, size)
            y -= 14
        return y

    label(42, 748, "DSAN 6000  /  BIG DATA AND CLOUD COMPUTING", 9, True)
    label(570, 748, "DECEMBER 1, 2026", 9, True, True)
    label(42, 710, "Banking77 expanded-data Spark report", 22, True)
    paragraph(687, "Spark converted the course CSV to Parquet. A separate overlap audit froze the machine learning split before fitting. The classifier and queue results in the app still use the original baseline.")
    line(640)
    label(42, 619, "Course release by source", 13, True)
    label(42, 599, "CSV source", 8.5, True)
    label(247, 599, "Rows", 8.5, True, True)
    label(326, 599, "Median chars", 8.5, True, True)
    for i, item in enumerate(olap["sources"]):
        y = 583 - 14*i
        label(42, y, item["source"], 8.4)
        label(247, y, f"{item['messages']:,}", 8.6, right=True)
        label(326, y, str(item["median_characters"]), 8.6, right=True)
    paragraph(599, f"Spark {olap['spark_version']} processed {olap['rows']:,} rows on {olap['master']} in {olap['seconds']:.2f} seconds, including profiling. All seven sources cover 77 intents.", 353, 217, 9.1)
    paragraph(530, "The course file includes 13,069 originals, 10 fewer training and 4 fewer test rows than the published PolyAI release.", 353, 217, 9.1)
    label(42, 466, "Frozen split", 14, True)
    xs = [42, 217, 296, 394, 502, 570]
    for i, text in enumerate(["Split", "Messages", "Share", "Original", "Synthetic", "Cores"]):
        label(xs[i], 446, text, 10, True, i > 0)
    line(438)
    for i, split in enumerate(["fit", "validation", "test"]):
        row = lock["splits"][split]
        fields = [split.title(), f"{row['rows']:,}", f"{100*row['rows']/lock['rows']:.2f}%",
                  f"{row['original_rows']:,}", f"{row['synthetic_rows']:,}", str(row["synthetic_cores"])]
        for j, field in enumerate(fields):
            label(xs[j], 422 - 19*i, field, 10.5, right=j > 0)
    line(375)
    paragraph(357, "The target was 80/10/10. All three splits contain 77 intents. Each of the six priority intents has at least one synthetic request family in every split.")
    label(42, 307, "What the overlap check found", 14, True)
    paragraph(286, f"All synthetic messages contain one of 231 recurring request cores. The audit also found {lock['repeated_normalized_texts']} repeated normalized texts and {lock['near_pairs']} similar wording pairs at a character TF-IDF cosine threshold of 0.92. All {lock['groups']:,} connected groups stay within one split.")
    paragraph(226, f"Two independent builds produced the same manifest. Spark matched every saved ID, source, and label to the OLAP facts. All 3,076 official course test rows stayed in test. Of the expanded test rows, {lock['splits']['test']['baseline_fit_group_rows']} share a group with the old fit set. Exclude those rows when comparing models.")
    label(42, 154, "What the test can measure", 14, True)
    paragraph(134, "The synthetic test covers 28 intents and repeats each request many times. Its priority share is 20.8%. Report original and synthetic outcomes separately, including how many priority misses each queue catches at the same review cap. Unobserved paraphrase links remain possible.")
    line(70)
    label(42, 55, f"Ingest: {olap['application_id']}     Split audit: {audit['application_id']}", 8.7)
    label(42, 40, "Reproduction commands and artifact checksums are linked in the repository README.", 8.7)
    label(570, 40, "1 / 1", 8.7, True, True)
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--olap", type=Path, default=Path("artifacts/expanded/course-v1/run_info"))
    parser.add_argument("--output", type=Path, default=Path("docs/expanded-spark-report.pdf"))
    args = parser.parse_args()
    info, = args.olap.glob("part-*")
    results = Path("results")
    render(json.loads(info.read_text()), json.loads((results / "expanded-split-lock.json").read_text()),
           json.loads((results / "expanded-spark-audit.json").read_text()), args.output)
