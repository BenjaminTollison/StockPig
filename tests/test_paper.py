"""The shared paper look: numbering, tables and the wording of chances."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import charts  # noqa: E402
import paper  # noqa: E402


def page():
    import pandas as pd
    import paper

    head = paper.start("First")
    paper.section("One")
    paper.table(pd.DataFrame({"A": ["x"], "B": [1.0]}), "Caption.", B=".2f")
    paper.section("Two")
    paper.table(pd.DataFrame({"A": ["y"]}), "Again.")
    head.write("Second", "Short.")


class PaperTests(unittest.TestCase):
    def test_numbers_start_again_on_every_run(self):
        app = AppTest.from_function(page).run()
        for _ in range(2):
            self.assertFalse(app.exception)
            self.assertEqual([x.value for x in app.title], ["Second"])
            self.assertEqual([x.value for x in app.header], ["1\u2003One", "2\u2003Two"])
            html = "".join(x.proto.body for x in app.get("html"))
            self.assertIn("<b>Table 1.</b> Caption.", html)
            self.assertIn("<b>Table 2.</b> Again.", html)
            app.run()

    def test_tables_escape_text_and_leave_gaps_blank(self):
        html = paper.table_html(pd.DataFrame({"<b>": ["A&M", None], "N": [1.234, np.nan]}), N=".1f")
        self.assertIn("&lt;b&gt;", html)
        self.assertIn("A&amp;M", html)
        self.assertIn(">1.2<", html)
        self.assertNotIn("nan", html.lower())

    def test_nothing_is_called_certain(self):
        said = [paper.percent(x, d) for x, d in ((1, 0), (0.9996, 1), (0, 1), (0.004, 0), (0.83, 0), (0.6372, 1))]
        self.assertEqual(said, ["over 99%", "over 99.9%", "under 0.1%", "under 1%", "83%", "63.7%"])

    def test_the_printed_page_stands_alone(self):
        html = paper.document("T", "A", ["<p>x</p>"])
        self.assertEqual(html.count("data:font/woff2;base64,"), 2)
        self.assertNotIn("http", html)

    def test_score_bands_add_up_from_scores_or_chances(self):
        scores = np.array([0, 2, 3, 20])
        for team in (("A", scores), ("A", np.array([0, 2, 3, 20]), np.full(4, 0.25))):
            data = charts.team_scores([team]).to_dict()["datasets"]
            rows = next(iter(data.values()))
            self.assertEqual([(row["Points"], row["Chance"]) for row in rows],
                             [("0 to 2", 0.5), ("3 to 5", 0.25), ("18 to 20", 0.25)])


if __name__ == "__main__":
    unittest.main()
