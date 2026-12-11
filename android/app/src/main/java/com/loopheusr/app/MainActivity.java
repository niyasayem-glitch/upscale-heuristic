package com.loopheusr.app;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.RadioGroup;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int REQ_PICK = 1001;
    private static final int MAX_INPUT_PX = 1600; // speed guard for phone
    private final ExecutorService exec = Executors.newSingleThreadExecutor();
    private volatile boolean busy = false;
    private TextView status;
    private TextView log;
    private ProgressBar progress;
    private ImageView preview;
    private RadioGroup scaleGroup;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        status = findViewById(R.id.status);
        log = findViewById(R.id.log);
        progress = findViewById(R.id.progress);
        preview = findViewById(R.id.preview);
        scaleGroup = findViewById(R.id.scaleGroup);
        Button pick = findViewById(R.id.btnPick);
        pick.setOnClickListener(v -> {
            if (busy) { toastStatus("Already working… please wait."); return; }
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("image/*");
            startActivityForResult(Intent.createChooser(i, "Pick photo"), REQ_PICK);
        });
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            final int scale = (scaleGroup.getCheckedRadioButtonId() == R.id.scale4) ? 4 : 2;
            startUpscale(uri, scale);
        }
    }

    private void startUpscale(final Uri uri, final int scale) {
        busy = true;
        setProgress(2, "Loading photo…");
        log.setText("Input: " + uri + "\nScale: " + scale + "x\n");
        exec.submit(() -> {
            long t0 = SystemClock.elapsedRealtime();
            try {
                Bitmap src = decodeScaled(uri, MAX_INPUT_PX);
                if (src == null) throw new RuntimeException("Could not decode image");
                ui(() -> preview.setImageBitmap(src));
                setProgress(10, "Decoding done (" + src.getWidth() + "x" + src.getHeight() + ")");

                int targetW = src.getWidth() * scale;
                int targetH = src.getHeight() * scale;
                appendLog("Target: " + targetW + "x" + targetH);

                Bitmap cur = src;
                int stage = 0;
                int totalStages = (int) Math.ceil(Math.log(scale) / Math.log(2));
                while (cur.getWidth() < targetW || cur.getHeight() < targetH) {
                    stage++;
                    int nw = Math.min(targetW, cur.getWidth() * 2);
                    int nh = Math.min(targetH, cur.getHeight() * 2);
                    final int sf = stage, st = totalStages;
                    final int sw = cur.getWidth(), sh = cur.getHeight();
                    setProgress(10 + (int) (70.0 * (stage - 1) / Math.max(1, totalStages)),
                            "Stage " + sf + "/" + st + ": " + sw + "x" + sh + " -> " + nw + "x" + nh);
                    Bitmap next = Bitmap.createScaledBitmap(cur, nw, nh, true); // bilinear
                    next = unsharpFast(next, 0.45f);
                    if (cur != src) cur.recycle();
                    cur = next;
                    final Bitmap previewBmp = cur;
                    ui(() -> preview.setImageBitmap(previewBmp));
                    appendLog("  stage " + sf + " done (" + nw + "x" + nh + ")");
                }

                setProgress(88, "Encoding PNG (lossless)…");
                File dir = new File(getExternalFilesDir(null), "out");
                if (!dir.exists()) dir.mkdirs();
                File f = new File(dir, "upscaled_" + scale + "x_" + System.currentTimeMillis() + ".png");
                OutputStream os = new FileOutputStream(f);
                cur.compress(Bitmap.CompressFormat.PNG, 100, os);
                os.close();
                long ms = SystemClock.elapsedRealtime() - t0;
                final String msg = "DONE in " + (ms / 1000.0) + "s\nSaved: " + f.getAbsolutePath() +
                        "\n" + src.getWidth() + "x" + src.getHeight() + " -> " + cur.getWidth() + "x" + cur.getHeight() +
                        "\nFormat: PNG (lossless)" +
                        "\n\nFor full 48x + max-quality native engine, use the CLI binary from the GitHub Release.";
                final Bitmap done = cur;
                ui(() -> { preview.setImageBitmap(done); progress.setProgress(100); status.setText("Done."); log.setText(msg); busy = false; });
            } catch (Exception e) {
                final String err = "Error: " + e.getMessage();
                ui(() -> { status.setText("Failed."); log.setText(err + "\n\nTry a smaller image or 2x."); progress.setProgress(0); busy = false; });
            }
        });
    }

    private Bitmap decodeScaled(Uri uri, int maxPx) throws Exception {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        InputStream in = getContentResolver().openInputStream(uri);
        BitmapFactory.decodeStream(in, null, o);
        if (in != null) in.close();
        int sample = 1;
        int maxDim = Math.max(o.outWidth, o.outHeight);
        while (maxDim / (sample * 2) >= maxPx) sample *= 2;
        BitmapFactory.Options o2 = new BitmapFactory.Options();
        o2.inSampleSize = sample;
        o2.inPreferredConfig = Bitmap.Config.ARGB_8888;
        InputStream in2 = getContentResolver().openInputStream(uri);
        Bitmap b = BitmapFactory.decodeStream(in2, null, o2);
        if (in2 != null) in2.close();
        return b;
    }

    // Faster unsharp: single pass, local arrays, no per-pixel object allocs.
    private Bitmap unsharpFast(Bitmap src, float amount) {
        int w = src.getWidth(), h = src.getHeight();
        int[] px = new int[w * h];
        int[] out = new int[w * h];
        src.getPixels(px, 0, w, 0, 0, w, h);
        System.arraycopy(px, 0, out, 0, px.length);
        for (int y = 1; y < h - 1; y++) {
            int row = y * w;
            for (int x = 1; x < w - 1; x++) {
                int i = row + x;
                int p = px[i];
                int pL = px[i - 1], pR = px[i + 1], pU = px[i - w], pD = px[i + w];
                int a = (p >>> 24) & 255;
                int r = (p >>> 16) & 255, g = (p >>> 8) & 255, b = p & 255;
                int br = ((pL>>>16)&255) + ((pR>>>16)&255) + ((pU>>>16)&255) + ((pD>>>16)&255);
                int bg = ((pL>>>8)&255) + ((pR>>>8)&255) + ((pU>>>8)&255) + ((pD>>>8)&255);
                int bb = (pL&255) + (pR&255) + (pU&255) + (pD&255);
                int nr = clamp(r + Math.round(amount * (r - br / 4.0f)));
                int ng = clamp(g + Math.round(amount * (g - bg / 4.0f)));
                int nb = clamp(b + Math.round(amount * (b - bb / 4.0f)));
                out[i] = (a << 24) | (nr << 16) | (ng << 8) | nb;
            }
        }
        Bitmap b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        b.setPixels(out, 0, w, 0, 0, w, h);
        return b;
    }

    private static int clamp(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
    private void setProgress(final int p, final String s) { ui(() -> { progress.setProgress(p); status.setText(s); }); }
    private void appendLog(final String s) { ui(() -> log.append("\n" + s)); }
    private void toastStatus(final String s) { status.setText(s); }
    private void ui(Runnable r) { runOnUiThread(r); }
}
