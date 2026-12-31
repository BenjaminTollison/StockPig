# StockPig for Android

NFL and college predictions laid out as a short paper, with a pick'em planner that works offline.
Each league has its own tab, its own predictions and its own pick'em settings.

- The app reads one data file made by `phone_data.py` on the desktop. The model is trained only
  there, with the Train button; the app says when that was and through which week.
- Plans, win chances and score ranges are worked out on the phone by Blood
  (`blood/stockpig.wasm`), so changing used teams, the goal week or the league rules needs no
  connection.
- While the app is on screen it asks for a new file at most every five minutes, and less often
  after the server refuses. A file that fails its checks is thrown away, and the last good one
  stays. Nothing is ever sent.

## Build

Needs JDK 17 and the Android SDK (platform 36).

```bash
uv run python phone_data.py android/starter/week.json   # optional: data packed with the app; make it again after updating
cd android
./gradlew :app:assembleDebug
```

The result is `app/build/outputs/apk/debug/app-debug.apk`. The app does not download anything
unless it is built with an address: `-PstockpigDataUrl=https://...`.

## Parts

| Where | What |
|---|---|
| `app/src/main/assets/app.js`, `style.css` | the pages |
| `app/src/main/assets/katex/` | KaTeX 0.19.6 (MIT licence), for the maths and the typeface |
| `app/src/main/java/.../DataFile.java` | the saved data file and the download limits |
| `app/src/main/java/.../MainActivity.java` | the window that shows the pages |
