package io.github.benjamintollison.stockpig;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.window.OnBackInvokedDispatcher;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Collections;

/** Shows the page in assets/, and fetches published files for it while the app is open. */
public class MainActivity extends Activity {
    /** Never fetched: it gives the page a stable origin, so its saved choices persist. */
    private static final String HOST = "stockpig.invalid";

    private Appearance appearance;
    private Remote remote;
    private WebView web;
    private volatile boolean onScreen;

    @Override
    protected void attachBaseContext(Context base) {
        super.attachBaseContext(base);
        appearance = new Appearance(this);
        appearance.beforeStart();
    }

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        remote = new Remote(this);
        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.setWebViewClient(new Assets());
        web.addJavascriptInterface(new Bridge(), "Phone");

        FrameLayout root = new FrameLayout(this);
        root.addView(web);
        if (Build.VERSION.SDK_INT >= 30) {
            // Recent Android draws apps behind the system bars; keep clear of them.
            getWindow().setDecorFitsSystemWindows(false);
            root.setOnApplyWindowInsetsListener((view, insets) -> {
                Insets i = insets.getInsets(WindowInsets.Type.systemBars()
                        | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                view.setPadding(i.left, i.top, i.right, i.bottom);
                return WindowInsets.CONSUMED;
            });
        }
        setContentView(root);
        appearance.paint(web);
        if (Build.VERSION.SDK_INT >= 33) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::goBack);
        }
        web.loadUrl("https://" + HOST + "/index.html");
    }

    /** The phone switched between light and dark, or the person chose another appearance. */
    @Override
    public void onConfigurationChanged(Configuration now) {
        super.onConfigurationChanged(now);
        repaint();
    }

    private void repaint() {
        if (web == null) return;
        appearance.paint(web);
        web.evaluateJavascript("window.themed && themed()", null);
    }

    /** Android 12 and older; newer versions use the callback registered in onCreate. */
    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        goBack();
    }

    private void goBack() {
        web.evaluateJavascript("window.goBack ? goBack() : false", handled -> {
            if (!"true".equals(handled)) moveTaskToBack(true);
        });
    }

    @Override
    protected void onResume() {
        super.onResume();
        web.onResume();
        onScreen = true;
        web.evaluateJavascript("window.resumed && resumed()", null);
    }

    /** Nothing is checked while the app isn't on screen. */
    @Override
    protected void onPause() {
        onScreen = false;
        web.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        ((FrameLayout) web.getParent()).removeView(web);
        web.destroy();
        web = null;
        super.onDestroy();
    }

    private final class Bridge {
        @JavascriptInterface
        public boolean dark() {
            return appearance.dark();
        }

        /** "phone", "light" or "dark". */
        @JavascriptInterface
        public String appearance() {
            return appearance.chosen();
        }

        @JavascriptInterface
        public void setAppearance(String wanted) {
            runOnUiThread(() -> {
                appearance.choose(wanted);
                repaint();
            });
        }

        /** The screen stays on during training, which stops when the phone sleeps. */
        @JavascriptInterface
        public void busy(boolean training) {
            runOnUiThread(() -> {
                int flag = WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON;
                if (training) getWindow().addFlags(flag);
                else getWindow().clearFlags(flag);
            });
        }
    }

    /** Serves the page's files from the app, the published files through Remote, and nothing else. */
    private final class Assets extends WebViewClient {
        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri address = request.getUrl();
            // Links to the data sources open in the person's browser, only when tapped.
            if (request.hasGesture() && "https".equals(address.getScheme()) && !HOST.equals(address.getHost())) {
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, address));
                } catch (android.content.ActivityNotFoundException noBrowser) {
                    // Nothing on this phone can open it.
                }
            }
            return true;
        }

        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri address = request.getUrl();
            String path = address.getPath();
            if (HOST.equals(address.getHost()) && path != null && path.startsWith("/remote/")) {
                Remote.Answer found = remote.answer(address, onScreen);
                return new WebResourceResponse(found.type, "utf-8", found.code, found.code == 200 ? "OK" : "Refused",
                        Collections.singletonMap("Cache-Control", "no-store"), found.body);
            }
            if (HOST.equals(address.getHost()) && path != null && path.length() > 1) {
                try {
                    return new WebResourceResponse(type(path), "utf-8", getAssets().open(path.substring(1)));
                } catch (IOException missing) {
                    // Falls through to "not found".
                }
            }
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Collections.emptyMap(),
                    new ByteArrayInputStream(new byte[0]));
        }

        private String type(String path) {
            if (path.endsWith(".html")) return "text/html";
            if (path.endsWith(".js")) return "text/javascript";
            if (path.endsWith(".json")) return "application/json";
            if (path.endsWith(".css")) return "text/css";
            if (path.endsWith(".woff2")) return "font/woff2";
            if (path.endsWith(".wasm")) return "application/wasm";
            return "application/octet-stream";
        }
    }
}
