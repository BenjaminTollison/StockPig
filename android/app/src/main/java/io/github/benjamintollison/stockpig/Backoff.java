package io.github.benjamintollison.stockpig;

/** How long to leave a server alone after it refuses: twice as long each time. */
final class Backoff {
    static final long LONGEST_WAIT_MS = 6 * 60 * 60_000L;
    static final long DAY_MS = 24 * 60 * 60_000L;

    final int refusals;
    final long until;

    private Backoff(int refusals, long until) {
        this.refusals = refusals;
        this.until = until;
    }

    /** Whether a noted time is still ahead. More than a day ahead means the phone's clock was changed. */
    static boolean ahead(long time, long now) {
        return time > now && time - now <= DAY_MS;
    }

    /**
     * Whether a server may be asked now: by itself not before {@code next}, when the person presses the
     * button already from {@code soon}, and never while the server wants to be left alone.
     */
    static boolean mayAsk(long next, long soon, long hold, long now, boolean pressed) {
        return !ahead(hold, now) && !ahead(pressed ? soon : next, now);
    }

    /**
     * After one more refusal. Refusals are only forgotten a day after the last wait ended: a file that
     * loads well says little about the next. Several at once count as one, and the longest wait holds.
     */
    static Backoff after(int refusals, long until, long now, long usual, long asked) {
        boolean held = ahead(until, now);
        if (!held && (until > now || now - until > DAY_MS)) refusals = 0;
        if (!held || refusals == 0) refusals = Math.min(refusals + 1, 10);
        long wait = Math.max(Math.min(usual << refusals, LONGEST_WAIT_MS), Math.min(asked, DAY_MS));
        return new Backoff(refusals, held ? Math.max(until, now + wait) : now + wait);
    }
}
