package io.github.benjamintollison.stockpig;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The published files, and only those: the page names a file, never an address. Each file is asked
 * about at most every five minutes (ESPN's polls and the depth charts every hour), or once a minute when the person
 * presses the button, and a server that refuses is left alone for longer each time. The page downloads just the parts of a file it needs.
 */
final class Remote {
    private static final long MINUTE = 60_000L;
    private static final long CHECK_MS = 5 * MINUTE;
    private static final long POLL_MS = 60 * MINUTE;
    private static final int LARGEST_PART = 32 * 1024 * 1024;

    private static final String GITHUB = "https://github.com/";
    private static final String NFLVERSE = GITHUB + "nflverse/nflverse-data/releases/download/";
    private static final String SPORTSDATAVERSE = GITHUB + "sportsdataverse/sportsdataverse-data/releases/download/";
    private static final String ESPN_SCORES = "https://site.api.espn.com/apis/site/v2/sports/football/";
    private static final String ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/rankings";
    private static final String ESPN_PRESEASON =
            "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/seasons/%s/types/1/weeks/1/rankings/1";
    private static final Pattern YEARLY = Pattern.compile("(nfl-plays|nfl-passing|nfl-charts|nfl-injuries|college-plays|college-games)-(20\\d\\d)");
    private static final Pattern LIVE = Pattern.compile("live-(nfl|college)-(20\\d{6})");
    private static final Pattern POLLS = Pattern.compile("polls-(20\\d\\d)-(\\d{1,2})");

    private final SharedPreferences notes;
    /** Where the last check of a file was sent on to: a short-lived address its parts are read from. */
    private final Map<String, URL> places = new ConcurrentHashMap<>();

    Remote(Context context) {
        notes = context.getApplicationContext().getSharedPreferences("remote", Context.MODE_PRIVATE);
    }

    static final class Answer {
        final int code;
        final String type;
        final InputStream body;

        Answer(int code, String type, byte[] body) {
            this.code = code;
            this.type = type;
            this.body = new ByteArrayInputStream(body);
        }

        static Answer json(Object... pairs) {
            JSONObject found = new JSONObject();
            try {
                for (int i = 0; i < pairs.length; i += 2) found.put((String) pairs[i], pairs[i + 1]);
            } catch (JSONException impossible) {
                throw new IllegalStateException(impossible);
            }
            return new Answer(200, "application/json", found.toString().getBytes(StandardCharsets.UTF_8));
        }

        static Answer refused(int code) {
            return new Answer(code, "text/plain", new byte[0]);
        }
    }

    /** /remote/{file}/check, /remote/{file}/bytes?from=&to=&etag= or /remote/{file}/json */
    Answer answer(Uri asked, boolean onScreen) {
        java.util.List<String> path = asked.getPathSegments();
        if (path.size() != 3) return Answer.refused(404);
        String file = path.get(1), address = address(file);
        if (address == null) return Answer.refused(404);
        boolean pressed = "1".equals(asked.getQueryParameter("pressed"));
        switch (path.get(2)) {
            case "check": return check(file, address, onScreen, pressed);
            case "bytes": return bytes(file, address, asked);
            case "json": return json(file, address, onScreen, pressed);
            default: return Answer.refused(404);
        }
    }

    private static String address(String file) {
        if (file.equals("nfl-games")) return NFLVERSE + "schedules/games.parquet";
        Matcher m = YEARLY.matcher(file);
        if (m.matches()) {
            switch (m.group(1)) {
                case "nfl-plays": return NFLVERSE + "pbp/play_by_play_" + m.group(2) + ".parquet";
                case "nfl-passing": return NFLVERSE + "stats_player/stats_player_week_" + m.group(2) + ".parquet";
                case "nfl-charts": return NFLVERSE + "depth_charts/depth_charts_" + m.group(2) + ".parquet";
                case "nfl-injuries": return NFLVERSE + "injuries/injuries_" + m.group(2) + ".parquet";
                case "college-plays": return SPORTSDATAVERSE + "espn_cfb_pbp/play_by_play_" + m.group(2) + ".parquet";
                default: return SPORTSDATAVERSE + "cfb_schedules/cfb_schedules_" + m.group(2) + ".parquet";
            }
        }
        m = LIVE.matcher(file);
        if (m.matches()) {
            return ESPN_SCORES + (m.group(1).equals("nfl") ? "nfl/scoreboard?" : "college-football/scoreboard?groups=80&limit=300&") + "dates=" + m.group(2);
        }
        m = POLLS.matcher(file);
        if (!m.matches()) return null;
        return Integer.parseInt(m.group(2)) <= 1 ? String.format(Locale.US, ESPN_PRESEASON, m.group(1))
                : ESPN + "?seasons=" + m.group(1) + "&types=2&weeks=" + m.group(2);
    }

    // ------------------------------------------------------------ the three questions

    /** The published version and size of a file, or why it wasn't asked for. */
    private Answer check(String file, String address, boolean onScreen, boolean pressed) {
        if (!onScreen || !due(file, address, pressed)) {
            return Answer.json("state", "wait", "until", held(address) ? notes.getLong("hold-" + server(address), 0) : 0, "checked", notes.getLong("checked-" + file, 0), "problem", notes.getString("problem-" + file, ""));
        }
        // Depth charts are the largest and come out about once a day.
        begin(file, file.startsWith("nfl-charts") ? POLL_MS : CHECK_MS);
        HttpURLConnection connection = null;
        try {
            // One byte is enough to learn the version and size.
            connection = open(new URL(address), 0, 1, null);
            int code = connection.getResponseCode();
            if (code == 404) {
                done(file);
                return Answer.json("state", "missing", "checked", System.currentTimeMillis());
            }
            if (code != 206) throw refusal(address, code, connection);
            String etag = connection.getHeaderField("ETag"), range = connection.getHeaderField("Content-Range");
            if (etag == null || range == null) throw new IOException("the server's answer was incomplete");
            long size = Long.parseLong(range.substring(range.lastIndexOf('/') + 1));
            places.put(file, connection.getURL());
            done(file);
            return Answer.json("state", "ok", "etag", etag, "size", size, "checked", System.currentTimeMillis());
        } catch (IOException | NumberFormatException e) {
            return Answer.json("state", "failed", "checked", notes.getLong("checked-" + file, 0), "problem", failed(file, address, e));
        } finally {
            if (connection != null) connection.disconnect();
        }
    }

    /** Part of a file, if it is still the version that was checked. */
    private Answer bytes(String file, String address, Uri asked) {
        HttpURLConnection connection = null;
        try {
            long from = Long.parseLong(asked.getQueryParameter("from")), to = Long.parseLong(asked.getQueryParameter("to"));
            String etag = asked.getQueryParameter("etag");
            URL place = places.get(file);
            if (etag == null || place == null || from < 0 || to <= from || to - from > LARGEST_PART) return Answer.refused(400);
            if (held(address)) return Answer.refused(503);
            connection = open(place, from, to, etag);
            int code = connection.getResponseCode();
            if (code != 206) {
                if (code != 412) refusal(address, code, connection);
                return Answer.refused(code == 412 ? 412 : 502);
            }
            byte[] part = read(connection.getInputStream(), (int) (to - from));
            return new Answer(200, "application/octet-stream", part);
        } catch (NumberFormatException e) {
            return Answer.refused(400);
        } catch (IOException e) {
            return Answer.refused(504);
        } finally {
            if (connection != null) connection.disconnect();
        }
    }

    /** ESPN's polls, or its scores of games under way. 503 means that it wasn't asked. */
    private Answer json(String file, String address, boolean onScreen, boolean pressed) {
        boolean live = LIVE.matcher(file).matches();
        if (!live && !POLLS.matcher(file).matches()) return Answer.refused(404);
        // One note per league, whatever the day.
        if (live) file = file.substring(0, file.lastIndexOf('-'));
        // The button looks for results and live scores. The polls keep their hour.
        if (!onScreen || !due(file, address, live && pressed)) return Answer.refused(503);
        begin(file, live ? CHECK_MS : POLL_MS);
        HttpURLConnection connection = null;
        try {
            connection = open(new URL(address), 0, 0, null);
            int code = connection.getResponseCode();
            if (code != 200) throw refusal(address, code, connection);
            byte[] body = read(connection.getInputStream(), 4 * 1024 * 1024);
            done(file);
            return new Answer(200, "application/json", body);
        } catch (IOException e) {
            failed(file, address, e);
            return Answer.refused(502);
        } finally {
            if (connection != null) connection.disconnect();
        }
    }

    // ------------------------------------------------------------ limits

    /** Waits are kept per file, and per server once it has refused. They outlast the app. */
    private boolean due(String file, String address, boolean pressed) {
        return Backoff.mayAsk(notes.getLong("next-" + file, 0), notes.getLong("soon-" + file, 0),
                notes.getLong("hold-" + server(address), 0), System.currentTimeMillis(), pressed);
    }

    private boolean held(String address) {
        return Backoff.ahead(notes.getLong("hold-" + server(address), 0), System.currentTimeMillis());
    }

    private static String server(String address) {
        return address.startsWith(GITHUB) ? "github" : "espn";
    }

    /** Counted before asking, so a crash can't cause a quick retry. */
    private void begin(String file, long wait) {
        long now = System.currentTimeMillis();
        notes.edit().putLong("next-" + file, now + wait).putLong("soon-" + file, now + MINUTE).apply();
    }

    private void done(String file) {
        notes.edit().putLong("checked-" + file, System.currentTimeMillis()).remove("problem-" + file).apply();
    }

    private String failed(String file, String address, Exception e) {
        SharedPreferences.Editor change = notes.edit();
        String said = e instanceof UnknownHostException ? "no connection" : said(e);
        // Nothing reached the server, so it can be tried again soon. Not when it was found and only the
        // place it sent us on to wasn't.
        if (e instanceof UnknownHostException && said(e).contains("\"" + Uri.parse(address).getHost() + "\"")) change.putLong("next-" + file, System.currentTimeMillis() + MINUTE / 2).remove("soon-" + file);
        change.putString("problem-" + file, said).apply();
        return said;
    }

    private static String said(Exception e) {
        return String.valueOf(e.getMessage());
    }

    /** Leaves the whole server alone after it says no, for twice as long each time. */
    private synchronized IOException refusal(String address, int code, HttpURLConnection connection) {
        if (code != 403 && code != 429 && code < 500) return new IOException("the server answered " + code);
        String server = server(address);
        Backoff next = Backoff.after(notes.getInt("refusals-" + server, 0), notes.getLong("hold-" + server, 0),
                System.currentTimeMillis(), server.equals("espn") && !address.contains("/scoreboard?") ? POLL_MS : CHECK_MS, retryAfter(connection.getHeaderField("Retry-After")));
        notes.edit().putInt("refusals-" + server, next.refusals).putLong("hold-" + server, next.until).apply();
        return new IOException("the server is busy (" + code + ")");
    }

    /** Seconds, or an HTTP date. */
    private static long retryAfter(String value) {
        if (value == null) return 0;
        long wait;
        try {
            wait = Long.parseLong(value.trim()) * 1000;
        } catch (NumberFormatException notSeconds) {
            try {
                wait = new SimpleDateFormat("EEE, dd MMM yyyy HH:mm:ss zzz", Locale.US).parse(value).getTime()
                        - System.currentTimeMillis();
            } catch (ParseException unreadable) {
                return 0;
            }
        }
        return Math.max(0, wait);
    }

    // ------------------------------------------------------------ one request

    /** Bytes {@code from} up to {@code to}, or the whole answer when {@code to} is 0. */
    private static HttpURLConnection open(URL place, long from, long to, String etag) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) place.openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(20_000);
        connection.setRequestProperty("User-Agent", "football-reports-app");
        // Parts are counted in the file's own bytes. A whole answer may come compressed; Android unpacks it.
        if (to > 0) {
            connection.setRequestProperty("Accept-Encoding", "identity");
            connection.setRequestProperty("Range", "bytes=" + from + "-" + (to - 1));
        }
        if (etag != null) connection.setRequestProperty("If-Match", etag);
        return connection;
    }

    private static byte[] read(InputStream in, int most) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(Math.min(most, 1 << 20));
        byte[] buffer = new byte[1 << 16];
        try (InputStream open = in) {
            for (int n; (n = open.read(buffer)) > 0; ) {
                if (out.size() + n > most) throw new IOException("the answer is too large");
                out.write(buffer, 0, n);
            }
        }
        return out.toByteArray();
    }
}
