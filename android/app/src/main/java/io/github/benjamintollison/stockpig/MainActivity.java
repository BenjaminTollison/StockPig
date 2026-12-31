package io.github.benjamintollison.stockpig;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.WindowInsets;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.window.OnBackInvokedDispatcher;

import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Collections;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Shows the page in assets/ and fetches its data file while the app is open. */
public class MainActivity extends Activity {
    /** Never fetched: it gives the page a stable origin, so its saved choices persist. */
    private static final String HOST = "stockpig.invalid";
    private static final long LOOK_MS = 30_000;

    private final ExecutorService network = Executors.newSingleThreadExecutor();
    private final Handler clock = new Handler(Looper.getMainLooper());
    private final Runnable look = this::lookForData;
    private DataFile data;
    private WebView web;
    private boolean ready;
    private boolean checking;
    private boolean onScreen;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        data = new DataFile(this);
        web = new WebView(this);
        web.setBackgroundColor(getColor(R.color.paper));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.setWebViewClient(new Assets());
        web.addJavascriptInterface(new Bridge(), "Phone");

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(getColor(R.color.paper));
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
        if (Build.VERSION.SDK_INT >= 33) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::goBack);
        }
        web.loadUrl("https://" + HOST + "/index.html");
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
        if (ready) web.evaluateJavascript("resumed()", null);
        lookForData();
    }

    /** Nothing is checked while the app isn't on screen. */
    @Override
    protected void onPause() {
        onScreen = false;
        clock.removeCallbacks(look);
        web.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        clock.removeCallbacks(look);
        network.shutdownNow();
        ((FrameLayout) web.getParent()).removeView(web);
        web.destroy();
        web = null;
        super.onDestroy();
    }

    private void lookForData() {
        clock.removeCallbacks(look);
        // The page can finish loading after the app has been left.
        if (!onScreen) return;
        clock.postDelayed(look, LOOK_MS);
        if (!ready || checking || BuildConfig.DATA_URL.isEmpty() || !data.due()) return;
        checking = true;
        network.execute(() -> {
            DataFile.Answer answer = null;
            String problem = null;
            try {
                answer = data.check();
            } catch (IOException e) {
                problem = e instanceof java.net.UnknownHostException ? "no connection" : e.getMessage();
            }
            DataFile.Answer found = answer;
            String said = problem;
            runOnUiThread(() -> {
                checking = false;
                if (web != null) receive(found, said);
            });
        });
    }

    /** The page checks a new file and answers with the text to keep, or null to refuse it. */
    private void receive(DataFile.Answer answer, String problem) {
        if (answer == null || answer.text == null) {
            tellStatus(problem);
            return;
        }
        web.evaluateJavascript("accept(" + JSONObject.quote(answer.text) + ")", reply -> {
            String said = null;
            try {
                Object keep = new JSONTokener(reply == null ? "null" : reply).nextValue();
                if (keep instanceof String) data.keep((String) keep, answer.etag);
                else said = "the new data file couldn't be used";
            } catch (JSONException | IOException e) {
                said = e.getMessage();
            }
            if (web != null) tellStatus(said);
        });
    }

    private void tellStatus(String problem) {
        web.evaluateJavascript("checked(" + data.lastChecked() + ","
                + (problem == null ? "null" : JSONObject.quote(problem)) + ")", null);
    }

    private final class Bridge {
        @JavascriptInterface
        public String savedData() {
            return data.read();
        }

        @JavascriptInterface
        public String starterData() {
            return data.readStarter();
        }

        @JavascriptInterface
        public boolean canUpdate() {
            return !BuildConfig.DATA_URL.isEmpty();
        }

        @JavascriptInterface
        public void pageReady() {
            runOnUiThread(() -> {
                if (web == null) return;
                ready = true;
                if (data.lastChecked() > 0) tellStatus(null);
                lookForData();
            });
        }
    }

    /** Serves the page's files from the app and nothing else. */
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
            if (path.endsWith(".css")) return "text/css";
            if (path.endsWith(".woff2")) return "font/woff2";
            if (path.endsWith(".wasm")) return "application/wasm";
            return "application/octet-stream";
        }
    }
}
