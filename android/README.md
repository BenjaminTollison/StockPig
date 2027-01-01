# StockPig for Android

The week's predicted scores, team rankings and survival reports for the NFL and the SEC, laid out as a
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
- New results load by themselves while the app is on screen, straight from nflverse and
  SportsDataverse. Each file is asked about at most every five minutes and ESPN's polls every hour,
  and less often after a server refuses. Only the needed columns are downloaded. Nothing about the
  person is sent.
- A failed download, a stopped run, a saved piece the phone can't read back or closing the app midway leaves the last good data and model in use.

## Build

Needs JDK 17, the Android SDK (platform 36) and Node. The desktop app must have downloaded both
leagues' seasons once.

```bash
node android/make_pack.mjs      # the seasons so far, about a minute; make it again before a new version
cd android
./gradlew :app:assembleDebug
```

The result is `app/build/outputs/apk/debug/app-debug.apk`.

## Parts

| Where | What |
|---|---|
| `app/src/main/assets/app.js`, `style.css` | the pages |
| `app/src/main/assets/model/brain.js` | data, saved models, training and reports; runs in its own worker |
| `app/src/main/assets/model/nfl.js`, `college.js` | each league's inputs, as in `nfl_model.py` and `predictor_core_gpu.py` |
| `app/src/main/assets/model/learn.js`, `ranking.js` | training runs, and team rankings as in `rankings.py` |
| `../blood/forest/`, `../blood/stockpig.wasm` | the random forest and other heavy arithmetic, in Blood |
| `app/src/main/assets/lib/parquet.js` | reads the published files: hyparquet and fzstd (MIT), bundled with esbuild |
| `app/src/main/assets/katex/` | KaTeX 0.19.6 (MIT licence), for the maths and the typeface |
| `app/src/main/java/.../Appearance.java`, `assets/theme.js` | light and dark, for the page, the window and the system bars |
| `app/src/main/res/mipmap-*` | the icon: `assets/StockPig-logo.png`, only resized |
| `app/src/main/java/.../Remote.java` | the only network code: which files, how often, and byte ranges |
