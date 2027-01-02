# StockPig for Android

The week's predicted scores, team rankings and survival reports for the NFL and college football, laid out as a
short paper. Each league has its own tab with three pages: the Score Predictor, with each game's point
distributions, the team rankings, and the survival report with the pick'em settings. The gear opens
Settings: light or dark, and each league's training settings and Train button.

After the regular season, college's Score Predictor lists the bowls and playoffs of every conference,
whatever week the source puts them in. The model learns from the games of every
top-division team. At a neutral site both teams count as playing away. A selector
under the abstract looks back at any tested week, with what the model predicted from earlier games only
beside the actual scores.

- **The phone trains its own model**, only when Train is pressed. It grows the same random forests as
  the desktop app and gets the same numbers (`tests/test_phone_model.py`). No server or desktop is involved.
- Every past week is tested with a forest grown only from the games before it. Those answers are kept,
  so later runs only test what is new. The app comes with them for the default settings. Any other
  setting is tested on the phone, which says how long it will take before it starts.
- An opened NFL game shows each team's assumed quarterback and what he adds or takes away in points. Another one can be
  chosen: the prediction changes without training, and the choice ends with the game.
- New results load by themselves while the app is on screen, straight from nflverse and
  SportsDataverse. Each file is asked about at most every five minutes, and ESPN's polls and the depth charts every hour,
  and less often after a server refuses. Refresh, in Settings, asks at once, each file at most once a minute,
  and never trains. Only the needed columns are downloaded. Models
  and settings stay on the phone; GitHub and ESPN can see its IP address, as with any download.
- While a game is due or under way, the league on screen also asks ESPN's scoreboard for its score, with
  one request every five minutes. That feed isn't documented, so a game is matched by ESPN's own number and both teams, and
  anything unexpected is left out. These scores are only shown (`model/live.js`): results, accuracy, rankings,
  plans and training come from nflverse and SportsDataverse alone.
- A failed download, a stopped run, a saved piece the phone can't read back or closing the app midway leaves the last good data and model in use.

## Build

Needs JDK 17, the Android SDK (platform 36) and Node. The desktop app must have downloaded both
leagues' seasons once.

```bash
node android/make_pack.mjs      # the seasons so far, about a minute; make it again before a new version
cd android
./gradlew :app:assembleDebug
```

The result is `app/build/outputs/apk/debug/app-debug.apk`, a test build. Use `:app:assembleRelease`
for a release; the result is `app/build/outputs/apk/release/app-release.apk`.

## Signing

Release builds are signed when these properties are in `~/.gradle/gradle.properties`.
Without them the result is `app-release-unsigned.apk`, which Android won't install.

```
stockpigStoreFile=/path/to/key.jks
stockpigStorePassword=...
stockpigKeyAlias=...
stockpigKeyPassword=...
```

Never commit the key or its password, and keep a backup of both. Android only accepts an
update signed with the same key as the installed app, so a lost key means everyone has to
uninstall first. Test builds have another key: uninstall one before installing a release, and
the other way round. Uninstalling removes the trained models and settings on the phone.

`apksigner verify --print-certs app-release.apk` shows which key signed a file.

## Parts

| Where | What |
|---|---|
| `app/src/main/assets/app.js`, `style.css` | the pages |
| `app/src/main/assets/model/brain.js` | data, saved models, training and reports; runs in its own worker |
| `app/src/main/assets/model/nfl.js`, `college.js` | each league's inputs, as in `nfl_model.py` and `predictor_core_gpu.py` |
| `app/src/main/assets/model/live.js` | scores of games under way, for showing only |
| `app/src/main/assets/model/learn.js`, `ranking.js` | training runs, and team rankings as in `rankings.py`; other college groups than the SEC are ranked when chosen |
| `../blood/forest/`, `../blood/stockpig.wasm` | the random forest and other heavy arithmetic, in Blood |
| `app/src/main/assets/lib/parquet.js` | reads the published files: hyparquet and fzstd (MIT), bundled with esbuild |
| `app/src/main/assets/katex/` | KaTeX 0.19.6 for the maths (MIT), and its fonts as the typeface (SIL Open Font License 1.1) |
| `app/src/main/assets/licenses.txt` | every licence and data credit, shown under Licences in Settings |
| `app/src/main/java/.../Appearance.java`, `assets/theme.js` | light and dark, for the page, the window and the system bars |
| `app/src/main/res/mipmap-*` | the icon: `assets/StockPig-logo.png`, only resized |
| `app/src/main/java/.../Remote.java` | the only network code: which files, how often, and byte ranges |
