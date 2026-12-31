package io.github.benjamintollison.stockpig;

import android.app.Activity;
import android.app.UiModeManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.Configuration;
import android.content.res.Resources;
import android.os.Build;
import android.view.View;
import android.view.WindowInsetsController;

/** Light, dark or like the phone: the person's choice, remembered, for everything the app shows. */
final class Appearance {
    private final Activity activity;
    private SharedPreferences notes;

    Appearance(Activity activity) {
        this.activity = activity;
    }

    String chosen() {
        if (notes == null) notes = activity.getSharedPreferences("app", Context.MODE_PRIVATE);
        return notes.getString("appearance", "phone");
    }

    boolean dark() {
        String chosen = chosen();
        if (!chosen.equals("phone")) return chosen.equals("dark");
        // With "phone" Android 12 and newer leave the app's own mode to the phone's.
        Resources asked = Build.VERSION.SDK_INT >= 31 ? activity.getResources() : Resources.getSystem();
        return (asked.getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
    }

    /** Before the window exists, so that it opens in the chosen mode. */
    void beforeStart() {
        if (Build.VERSION.SDK_INT >= 31 || chosen().equals("phone")) return;
        Configuration own = new Configuration();
        own.uiMode = night(dark());
        activity.applyOverrideConfiguration(own);
    }

    void choose(String wanted) {
        if (!wanted.equals("light") && !wanted.equals("dark")) wanted = "phone";
        chosen();
        notes.edit().putString("appearance", wanted).apply();
        // Android 12 and newer remember this themselves and open the app with it.
        if (Build.VERSION.SDK_INT >= 31) {
            activity.getSystemService(UiModeManager.class).setApplicationNightMode(
                    wanted.equals("light") ? UiModeManager.MODE_NIGHT_NO
                            : wanted.equals("dark") ? UiModeManager.MODE_NIGHT_YES : UiModeManager.MODE_NIGHT_AUTO);
        }
    }

    /** The window, the system bars and the theme that dropdown lists use. */
    @SuppressWarnings("deprecation")
    void paint(View page) {
        boolean dark = dark();
        if (Build.VERSION.SDK_INT < 31) {
            Resources own = activity.getResources();
            Configuration now = new Configuration(own.getConfiguration());
            now.uiMode = (now.uiMode & ~Configuration.UI_MODE_NIGHT_MASK) | night(dark);
            own.updateConfiguration(now, own.getDisplayMetrics());
        }
        activity.setTheme(R.style.AppTheme);
        int paper = activity.getColor(dark ? R.color.paper_dark : R.color.paper_light);
        page.setBackgroundColor(paper);
        ((View) page.getParent()).setBackgroundColor(paper);
        activity.getWindow().getDecorView().setBackgroundColor(paper);
        activity.getWindow().setStatusBarColor(paper);
        // Android 7 can't draw dark buttons on a light bar.
        activity.getWindow().setNavigationBarColor(Build.VERSION.SDK_INT >= 26 ? paper : 0xFF000000);
        if (Build.VERSION.SDK_INT >= 30) {
            int bars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
            page.getRootView().getWindowInsetsController().setSystemBarsAppearance(dark ? 0 : bars, bars);
        } else {
            View window = activity.getWindow().getDecorView();
            int bars = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | (Build.VERSION.SDK_INT >= 26 ? View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR : 0);
            window.setSystemUiVisibility(dark ? window.getSystemUiVisibility() & ~bars : window.getSystemUiVisibility() | bars);
        }
    }

    private static int night(boolean dark) {
        return dark ? Configuration.UI_MODE_NIGHT_YES : Configuration.UI_MODE_NIGHT_NO;
    }
}
