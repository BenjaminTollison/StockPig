package io.github.benjamintollison.stockpig;

import android.content.Context;
import android.content.SharedPreferences;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.Locale;

/**
 * The weekly data file: the last good copy on the phone, and a careful way to ask for a newer one.
 * The server is asked at most every five minutes, and less often after it refuses.
 */
final class DataFile {
    static final long CHECK_MS = 5 * 60_000L;
    private static final long LONGEST_WAIT_MS = 6 * 3_600_000L;
    private static final long LONGEST_ASKED_MS = 24 * 3_600_000L;
    private static final int MAX_BYTES = 4 * 1024 * 1024;

    /** What a check found. {@code text} is set only when there is a new file. */
    static final class Answer {
        String text;
        String etag;
    }

    private final Context context;
    private final SharedPreferences notes;
    private final File saved;

    DataFile(Context context) {
        this.context = context.getApplicationContext();
        notes = this.context.getSharedPreferences("data_file", Context.MODE_PRIVATE);
        saved = new File(this.context.getFilesDir(), "week.json");
    }

    /** The last good file, else the one packed with the app, else null. */
    String read() {
        try (InputStream in = new FileInputStream(saved)) {
            return text(in);
        } catch (IOException missing) {
            return readStarter();
        }
    }

    String readStarter() {
        try (InputStream in = context.getAssets().open("week.json")) {
            return text(in);
        } catch (IOException none) {
            return null;
        }
    }

    /** Keep a file the page has checked. Written beside the old one and swapped in. */
    void keep(String text, String etag) throws IOException {
        File fresh = new File(saved.getPath() + ".new");
        try (FileOutputStream out = new FileOutputStream(fresh)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (!fresh.renameTo(saved)) throw new IOException("The new data file couldn't be saved");
        notes.edit().putString("etag", etag).apply();
    }

    boolean due() {
        long wait = notes.getLong("next", 0) - System.currentTimeMillis();
        // A longer wait than any set here means the clock was changed.
        return wait <= 0 || wait > LONGEST_ASKED_MS;
    }

    long lastChecked() {
        return notes.getLong("checked", 0);
    }

    /** Ask the server once. Throws when it can't be reached or refuses. */
    Answer check() throws IOException {
        // Counted before asking, so a crash or a lost connection can't cause a quick retry.
        plan(CHECK_MS, notes.getInt("refusals", 0));
        HttpURLConnection connection = (HttpURLConnection) new URL(BuildConfig.DATA_URL).openConnection();
        try {
            connection.setConnectTimeout(15_000);
            connection.setReadTimeout(20_000);
            String etag = notes.getString("etag", null);
            if (etag != null && saved.exists()) connection.setRequestProperty("If-None-Match", etag);
            int code = connection.getResponseCode();
            if (code == 403 || code == 429 || code >= 500) {
                int refusals = Math.min(notes.getInt("refusals", 0) + 1, 10);
                long wait = Math.min(CHECK_MS << refusals, LONGEST_WAIT_MS);
                plan(Math.max(wait, retryAfter(connection.getHeaderField("Retry-After"))), refusals);
                throw new IOException("the server is busy (" + code + ")");
            }
            Answer answer = new Answer();
            if (code == HttpURLConnection.HTTP_OK) {
                try (InputStream in = connection.getInputStream()) {
                    answer.text = text(in);
                }
                answer.etag = connection.getHeaderField("ETag");
            } else if (code != HttpURLConnection.HTTP_NOT_MODIFIED) {
                throw new IOException("no data file is published (" + code + ")");
            }
            notes.edit().putLong("checked", System.currentTimeMillis()).putInt("refusals", 0).apply();
            return answer;
        } finally {
            connection.disconnect();
        }
    }

    private void plan(long wait, int refusals) {
        notes.edit().putLong("next", System.currentTimeMillis() + wait).putInt("refusals", refusals).apply();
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
        return Math.max(0, Math.min(wait, LONGEST_ASKED_MS));
    }

    private static String text(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[16384];
        for (int n; (n = in.read(buffer)) > 0; ) {
            if (out.size() + n > MAX_BYTES) throw new IOException("the data file is too large");
            out.write(buffer, 0, n);
        }
        return out.toString("UTF-8");
    }
}
