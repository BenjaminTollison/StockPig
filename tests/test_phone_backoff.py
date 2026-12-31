"""How long the phone app leaves a server alone after it refuses."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parent.parent / "android/app/src/main/java/io/github/benjamintollison/stockpig/Backoff.java"
JAVA = shutil.which("javac", path=os.pathsep.join([os.environ.get("JAVA_HOME", "") + "/bin", os.environ.get("PATH", "")]))
ASK = """package io.github.benjamintollison.stockpig;
class Ask {
    public static void main(String[] a) {
        for (String call : a) {
            String[] n = call.split(",");
            Backoff b = Backoff.after(Integer.parseInt(n[0]), Long.parseLong(n[1]), Long.parseLong(n[2]), Long.parseLong(n[3]), Long.parseLong(n[4]));
            System.out.println(b.refusals + " " + b.until);
        }
    }
}
"""
MINUTE = 60_000
HOUR, DAY = 60 * MINUTE, 24 * 60 * MINUTE
NOW = 1_800_000_000_000


@unittest.skipUnless(JAVA, "needs a JDK")
class BackoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        ask = Path(cls.folder.name) / "Ask.java"
        ask.write_text(ASK)
        subprocess.run([JAVA, "-d", cls.folder.name, str(SOURCE), str(ask)], check=True)

    def after(self, refusals, until, now=NOW, usual=5 * MINUTE, asked=0):
        done = subprocess.run(
            [str(Path(JAVA).with_name("java")), "-cp", self.folder.name, "io.github.benjamintollison.stockpig.Ask", f"{refusals},{until},{now},{usual},{asked}"],
            check=True, capture_output=True, text=True,
        )
        count, end = map(int, done.stdout.split())
        return count, end - now

    def test_the_wait_doubles_even_when_checks_work_in_between(self):
        count, until, now, waits = 0, 0, NOW, []
        for _ in range(8):
            count, wait = self.after(count, until, now)
            waits.append(wait // MINUTE)
            until = now + wait
            now = until + 5 * MINUTE
        self.assertEqual(waits, [10, 20, 40, 80, 160, 320, 360, 360])

    def test_refusals_at_the_same_time_count_once_and_the_longest_wait_holds(self):
        self.assertEqual(self.after(1, NOW + 3 * HOUR), (1, 3 * HOUR))
        self.assertEqual(self.after(1, NOW + 10 * MINUTE, asked=2 * HOUR), (1, 2 * HOUR))

    def test_a_quiet_day_or_a_changed_clock_starts_over(self):
        self.assertEqual(self.after(6, NOW - DAY - 1), (1, 10 * MINUTE))
        self.assertEqual(self.after(6, NOW + 3 * DAY), (1, 10 * MINUTE))

    def test_no_server_can_ask_for_more_than_a_day(self):
        self.assertEqual(self.after(0, 0, asked=9 * DAY), (1, DAY))


if __name__ == "__main__":
    unittest.main()
