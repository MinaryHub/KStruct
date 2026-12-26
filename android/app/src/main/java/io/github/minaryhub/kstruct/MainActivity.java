package io.github.minaryhub.kstruct;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.ConsoleMessage;
import android.webkit.JavascriptInterface;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Collections;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The window around the viewer (assets/viewer): hands it the files other apps pass on or the
 * person picks, and keeps the last ones. The viewer runs in a WebView that is given only the
 * app's own files; the app has no permission to use the network.
 */
public final class MainActivity extends Activity {
    private static final String TAG = "KStruct";
    /** Never looked up: the name Android sets aside for pages that come with an app. */
    private static final String HOST = "appassets.androidplatform.net";
    private static final String START = "https://" + HOST + "/assets/viewer/index.html";
    private static final int PICK = 1;
    private static final String SHOWING = "showing";

    private final ExecutorService reader = Executors.newSingleThreadExecutor();
    private Results results;
    private FrameLayout frame;
    private WebView web;

    // shared with the thread the viewer calls from
    private final Object lock = new Object();
    private boolean ready; // the viewer has asked for what is waiting
    private JSONObject waiting = new JSONObject();
    private String showing = "";

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        results = new Results(new File(getFilesDir(), "results"));
        frame = new FrameLayout(this);
        frame.setBackgroundColor(getColor(R.color.surface));
        frame.setOnApplyWindowInsetsListener((view, insets) -> keepClear(view, insets));
        setContentView(frame);
        if (state == null) {
            take(getIntent());
        } else {
            hold("id", state.getString(SHOWING, ""));
        }
        startViewer();
    }

    /** Keep the page clear of the status bar, the navigation bar and a notch. */
    private static WindowInsets keepClear(View view, WindowInsets insets) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Insets bars = insets.getInsets(
                    WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return WindowInsets.CONSUMED;
        }
        view.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
        return insets.consumeSystemWindowInsets();
    }

    @SuppressLint("SetJavaScriptEnabled") // only the pages of this app are ever loaded
    private void startViewer() {
        web = new WebView(this);
        web.setBackgroundColor(getColor(R.color.window));
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setGeolocationEnabled(false);
        web.setWebViewClient(new Pages());
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onConsoleMessage(ConsoleMessage message) {
                Log.println(message.messageLevel() == ConsoleMessage.MessageLevel.ERROR
                        ? Log.ERROR : Log.INFO, TAG, message.message());
                return true;
            }
        });
        web.addJavascriptInterface(new Bridge(), "KStructApp");
        WebView.setWebContentsDebuggingEnabled(BuildConfig.DEBUG);
        frame.addView(web);
        web.loadUrl(START);
    }

    // --- the files -------------------------------------------------------------------------

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        take(intent);
    }

    /** A file opened with or shared to this app. */
    private void take(Intent intent) {
        if ((intent.getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) {
            return; // reopened from the recent apps: the right to read that file has ended
        }
        Uri uri = null;
        if (Intent.ACTION_VIEW.equals(intent.getAction())) {
            uri = intent.getData();
        } else if (Intent.ACTION_SEND.equals(intent.getAction())) {
            uri = shared(intent);
        }
        if (uri != null) {
            read(uri);
        }
    }

    @SuppressWarnings("deprecation") // the typed getter came with Android 13
    private static Uri shared(Intent intent) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            return intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri.class);
        }
        return intent.getParcelableExtra(Intent.EXTRA_STREAM);
    }

    private void pick() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE)
                .setType("*/*") // no file manager knows the type of a .ksr file
                .putExtra(Intent.EXTRA_TITLE, getString(R.string.pick));
        try {
            startActivityForResult(intent, PICK);
        } catch (ActivityNotFoundException e) {
            Toast.makeText(this, R.string.no_picker, Toast.LENGTH_LONG).show();
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == PICK && result == RESULT_OK && data != null && data.getData() != null) {
            read(data.getData());
        }
    }

    /** Copy a file into the app (the right to read it ends with this visit) and show it. */
    private void read(Uri uri) {
        reader.execute(() -> {
            String kind = "id";
            String value;
            try {
                value = results.add(getContentResolver(), uri);
            } catch (Results.TooBig e) {
                kind = "problem";
                value = "tooBig";
            } catch (IOException | RuntimeException e) { // RuntimeException: the other app's
                Log.w(TAG, "cannot read the file", e);
                kind = "problem";
                value = "unreadable";
            }
            tell(kind, value);
        });
    }

    /** Pass a file or a problem to the viewer, or keep it until the viewer asks. */
    private void tell(String kind, String value) {
        synchronized (lock) {
            if (!ready) {
                hold(kind, value);
                return;
            }
        }
        String call = "id".equals(kind) ? "open" : "fail";
        runOnUiThread(() -> {
            if (!isDestroyed()) {
                web.evaluateJavascript(
                        "kstruct." + call + "(" + JSONObject.quote(value) + ")", null);
            }
        });
    }

    private void hold(String kind, String value) {
        if (value.isEmpty()) {
            return;
        }
        synchronized (lock) {
            try {
                waiting = new JSONObject().put(kind, value);
            } catch (JSONException e) {
                throw new IllegalStateException(e); // never: neither is null
            }
        }
    }

    /** What the viewer can ask of the app (KStructApp in app.js). Not on the UI thread. */
    private final class Bridge {
        @JavascriptInterface
        public String version() {
            return BuildConfig.VERSION_NAME;
        }

        @JavascriptInterface
        public void pick() {
            runOnUiThread(MainActivity.this::pick);
        }

        @JavascriptInterface
        public String recent() {
            return results.list().toString();
        }

        @JavascriptInterface
        public void forget(String id) {
            results.forget(id);
        }

        @JavascriptInterface
        public String waiting() {
            synchronized (lock) {
                String answer = waiting.toString();
                waiting = new JSONObject();
                ready = true;
                return answer;
            }
        }

        /** The kept file on the screen ("" on the start page), to come back to. */
        @JavascriptInterface
        public void showing(String id) {
            synchronized (lock) {
                showing = id;
            }
        }
    }

    // --- the pages -------------------------------------------------------------------------

    /** Answers every request from the app itself; there is no other source. */
    private final class Pages extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            String path = url.getPath();
            try {
                if (HOST.equals(url.getHost()) && path != null) {
                    if (path.startsWith("/assets/")) {
                        String name = path.substring("/assets/".length());
                        return answer(type(name), getAssets().open(name));
                    }
                    if (path.startsWith("/results/")) {
                        File file = results.file(path.substring("/results/".length()));
                        if (file != null) {
                            return answer("application/octet-stream", new FileInputStream(file));
                        }
                    }
                }
            } catch (IOException e) {
                Log.w(TAG, "no such file: " + path);
            }
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found",
                    Collections.emptyMap(), new ByteArrayInputStream(new byte[0]));
        }

        private WebResourceResponse answer(String type, InputStream data) {
            return new WebResourceResponse(type, "utf-8", data);
        }

        private String type(String name) {
            if (name.endsWith(".html")) {
                return "text/html";
            }
            if (name.endsWith(".js")) {
                return "text/javascript"; // modules are refused under any other name
            }
            if (name.endsWith(".css")) {
                return "text/css";
            }
            return name.endsWith(".png") ? "image/png" : "application/octet-stream";
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            return !START.equals(request.getUrl().toString());
        }

        /** Out of memory, most likely: start again without the file instead of crashing. */
        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            Log.e(TAG, "the viewer stopped");
            synchronized (lock) {
                ready = false;
                showing = "";
            }
            MainActivity.this.hold("problem", "tooBig");
            frame.removeView(view);
            view.destroy();
            startViewer();
            return true;
        }
    }

    // --- the life of the window ------------------------------------------------------------

    @Override
    @SuppressWarnings("deprecation") // still how a back press arrives without a library
    public void onBackPressed() {
        web.evaluateJavascript("globalThis.kstruct ? kstruct.back() : false", handled -> {
            if (!"true".equals(handled)) {
                finish();
            }
        });
    }

    @Override
    protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        synchronized (lock) {
            state.putString(SHOWING, showing);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        web.onResume();
    }

    @Override
    protected void onPause() {
        web.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        reader.shutdown();
        frame.removeView(web);
        web.destroy();
        super.onDestroy();
    }
}
