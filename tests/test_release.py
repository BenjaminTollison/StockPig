"""What a public release has to have: signing without secrets in the repository, and the licences."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "android/app/src/main/assets"


# What may follow a password's name: the instructions' placeholder, and the build reading it from outside.
ALLOWED = {"...", 'providers.gradleProperty("stockpigStorePassword").get()', 'providers.gradleProperty("stockpigKeyPassword").get()'}


def holds_password(text: str) -> bool:
    """Whether a password is written out. Says only yes or no, so a failing test can't print it."""
    return any(value.strip() not in ALLOWED for value in re.findall(r"(?im)password[\"']?[ \t]*[:=][ \t]*(\S.*)$", text))


class Release(unittest.TestCase):
    def test_a_written_password_is_noticed(self):
        for line in ("stockpigStorePassword=abc", "stockpigKeyPassword : abc", "storePassword = \"abc\"", "stockpigStorePassword=...abc", "a=b\nkeyPassword=abc\nc=d"):
            self.assertTrue(holds_password(line))
        for line in ("stockpigStorePassword=...", 'keyPassword = providers.gradleProperty("stockpigKeyPassword").get()', "a key and its password, and keep"):
            self.assertFalse(holds_password(line))

    @unittest.skipUnless((ROOT / ".git").exists(), "a source download has no git history to list the tracked files from")
    def test_no_key_or_password_is_tracked(self):
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual([name for name in tracked if re.search(r"\.(jks|keystore|p12|pfx)$", name)], [])
        for name in tracked:
            if name.endswith(("gradle.properties", ".kts", ".md")):
                self.assertFalse(holds_password((ROOT / name).read_text()), f"{name} has a password written out")

    def test_the_build_signs_only_with_the_key_outside_the_repository(self):
        build = (ROOT / "android/app/build.gradle.kts").read_text()
        for name in ("StoreFile", "StorePassword", "KeyAlias", "KeyPassword"):
            self.assertTrue(f'providers.gradleProperty("stockpig{name}")' in build, name)
        self.assertTrue("isDebuggable = false" in build)
        self.assertNotIn("setWebContentsDebuggingEnabled", "".join(p.read_text() for p in (ROOT / "android/app/src/main/java").rglob("*.java")))

    def test_every_part_has_its_licence_in_the_app(self):
        text = (ASSETS / "licenses.txt").read_text()
        for needed in ("Khan Academy", "SIL OPEN FONT LICENSE Version 1.1", "Design Science", "hyparquet", "Arjun Barrett", "Copyright (c) 2026 Anomaly",
                       "FDLIBM", "musl", "https://creativecommons.org/licenses/by/4.0/", "nflverse", "SportsDataverse"):
            self.assertIn(needed, text)
        for part in (ROOT / "LICENSE", ASSETS / "katex/LICENSE", ASSETS / "katex/fonts/OFL.txt", ASSETS / "lib/LICENSES.txt"):
            self.assertIn(part.read_text().strip(), text, part.name)
        self.assertEqual((ROOT / "static/KaTeX-FONTS-OFL.txt").read_text(), (ASSETS / "katex/fonts/OFL.txt").read_text())


if __name__ == "__main__":
    unittest.main()
