package com.loopheusr.app;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;
import androidx.core.content.FileProvider;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public class MainActivity extends Activity {
    private static final int REQ_PICK = 1001;
    private final ExecutorService exec = Executors.newSingleThreadExecutor();
    private volatile boolean busy = false;
    private volatile boolean cancel = false;
    private Future<?> running;
    private TextView status;
    private TextView detail;
    private TextView log;
    private ProgressBar progress;
    private ImageView preview;
    private RadioGroup scaleGroup;
    private RadioGroup qualityGroup;
    private RadioGroup limitGroup;
    private Button btnPick;
    private Button btnCancel;
    private Button btnShare;
    private TextView heroStat;
    private File lastOutput;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        status = findViewById(R.id.status);
        detail = findViewById(R.id.detail);
        log = findViewById(R.id.log);
        progress = findViewById(R.id.progress);
        preview = findViewById(R.id.preview);
        scaleGroup = findViewById(R.id.scaleGroup);
        qualityGroup = findViewById(R.id.qualityGroup);
        limitGroup = findViewById(R.id.limitGroup);
        btnPick = findViewById(R.id.btnPick);
        btnCancel = findViewById(R.id.btnCancel);
        btnShare = findViewById(R.id.btnShare);
        heroStat = findViewById(R.id.heroStat);

        btnPick.setOnClickListener(v -> {
            if (busy) { Toast.makeText(this, "Already working — tap Cancel first.", Toast.LENGTH_SHORT).show(); return; }
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("image/*");
            startActivityForResult(Intent.createChooser(i, "Pick photo"), REQ_PICK);
        });
        btnCancel.setOnClickListener(v -> {
            if (busy) { cancel = true; status.setText("Cancelling…"); appendLog("Cancel requested."); }
        });
        btnShare.setOnClickListener(v -> shareLast());
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK && resultCode == RESULT_OK && data != null && data.getData() != null) {
            startUpscale(data.getData(), selectedScale(), selectedQuality(), selectedLimit());
        }
    }

    private int selectedScale() {
        int id = scaleGroup.getCheckedRadioButtonId();
        if (id == R.id.scale4) return 4;
        if (id == R.id.scale8) return 8;
        return 2;
    }
    private String selectedQuality() {
        int id = qualityGroup.getCheckedRadioButtonId();
        if (id == R.id.qFast) return "fast";
        if (id == R.id.qQuality) return "max";
        return "balanced";
    }
    private int selectedLimit() {
        int id = limitGroup.getCheckedRadioButtonId();
        if (id == R.id.lim1200) return 1200;
        if (id == R.id.limMax) return Integer.MAX_VALUE;
        return 1600;
    }

    private void startUpscale(final Uri uri, final int scale, final String quality, final int maxPx) {
        busy = true; cancel = false; lastOutput = null;
        btnShare.setEnabled(false);
        progress.setIndeterminate(false);
        progress.setProgress(1);
        status.setText("Loading photo…");
        detail.setText("Scale " + scale + "x • " + quality + " • input limit " + (maxPx==Integer.MAX_VALUE?"original":maxPx+"px"));
        log.setText("Input: " + uri + "\nScale: " + scale + "x\nQuality: " + quality + "\nInput limit: " + (maxPx==Integer.MAX_VALUE?"original":maxPx+"px") + "\n");
        running = exec.submit(() -> {
            long t0 = SystemClock.elapsedRealtime();
            try {
                setProgress(3, "Reading image…");
                Bitmap src = decodeScaled(uri, maxPx);
                if (src == null) throw new RuntimeException("Could not decode image (unsupported or too large)");
                if (cancel) throw new RuntimeException("Cancelled");
                final Bitmap srcPrev = src;
                ui(() -> preview.setImageBitmap(srcPrev));
                appendLog("Decoded: " + src.getWidth() + "x" + src.getHeight());
                int targetW = src.getWidth() * scale;
                int targetH = src.getHeight() * scale;
                long estMp = (long) targetW * (long) targetH;
                appendLog("Target: " + targetW + "x" + targetH + " (" + String.format("%.1f", estMp/1000000.0) + " MP)");
                // Safety guard: avoid OOM on huge outputs
                long maxOutPx = quality.equals("max") ? 9000000L : 16000000L; // 9MP / 16MP output guard
                if (estMp > maxOutPx) {
                    throw new RuntimeException("Output too large for phone memory (" + targetW + "x" + targetH + "). Use smaller scale or smaller input limit.");
                }

                Bitmap cur = src;
                int totalStages = (int) Math.ceil(Math.log(scale) / Math.log(2));
                int stage = 0;
                while (cur.getWidth() < targetW || cur.getHeight() < targetH) {
                    if (cancel) throw new RuntimeException("Cancelled");
                    stage++;
                    int nw = Math.min(targetW, cur.getWidth() * 2);
                    int nh = Math.min(targetH, cur.getHeight() * 2);
                    final int sf = stage, st = totalStages, sw = cur.getWidth(), sh = cur.getHeight();
                    setProgress(5 + (int) (75.0 * (stage - 1) / Math.max(1, totalStages)),
                            "Working… stage " + sf + "/" + st + " (" + sw + "x" + sh + " → " + nw + "x" + nh + ")");
                    long st0 = SystemClock.elapsedRealtime();
                    Bitmap next = Bitmap.createScaledBitmap(cur, nw, nh, true);
                    // Sharpen passes depend on quality
                    int passes = quality.equals("fast") ? 0 : (quality.equals("max") ? 2 : 1);
                    float amount = quality.equals("fast") ? 0f : (quality.equals("max") ? 0.55f : 0.40f);
                    for (int p = 0; p < passes; p++) {
                        if (cancel) throw new RuntimeException("Cancelled");
                        setProgress(5 + (int) (75.0 * (stage - 1 + (p + 1.0) / (passes + 1.0)) / Math.max(1, totalStages)),
                                "Sharpening… stage " + sf + "/" + st + " pass " + (p + 1) + "/" + passes);
                        next = unsharpFast(next, amount);
                    }
                    if (cur != src) cur.recycle();
                    cur = next;
                    final Bitmap previewBmp = cur;
                    ui(() -> preview.setImageBitmap(previewBmp));
                    appendLog("  stage " + sf + "/" + st + " done in " + ((SystemClock.elapsedRealtime()-st0)/1000.0) + "s -> " + nw + "x" + nh);
                }

                if (cancel) throw new RuntimeException("Cancelled");
                setProgress(90, "Saving PNG (lossless)…");
                File dir = new File(getExternalFilesDir(null), "out");
                if (!dir.exists()) dir.mkdirs();
                String name = "upscaled_" + scale + "x_" + quality + "_" + System.currentTimeMillis() + ".png";
                File f = new File(dir, name);
                OutputStream os = new FileOutputStream(f);
                cur.compress(Bitmap.CompressFormat.PNG, 100, os); // PNG is lossless; quality param ignored
                os.close();
                lastOutput = f;
                final long ms = SystemClock.elapsedRealtime() - t0;
                final Bitmap doneBmp = cur;
                final String doneMsg = "Done in " + String.format("%.2f", ms / 1000.0) + "s";
                final String doneDetail = src.getWidth() + "x" + src.getHeight() + " → " + doneBmp.getWidth() + "x" + doneBmp.getHeight() + " • PNG lossless";
                final String doneLog = "Saved: " + f.getAbsolutePath() + "\nSize: " + (f.length()/1024) + " KB\nTime: " + String.format("%.2f", ms/1000.0) + "s\n\nFor 24x/32x/48x max-quality native engine use the CLI binary from GitHub Release.";
                final String hero = "Last: " + doneBmp.getWidth() + "×" + doneBmp.getHeight() + " • " + String.format("%.1fs", ms/1000.0) + " • PNG";
                ui(() -> {
                    preview.setImageBitmap(doneBmp);
                    progress.setProgress(100);
                    status.setText(doneMsg);
                    detail.setText(doneDetail);
                    log.setText(doneLog);
                    btnShare.setEnabled(true);
                    heroStat.setText(hero);
                    busy = false;
                });
            } catch (OutOfMemoryError oom) {
                ui(() -> {
                    status.setText("Out of memory");
                    detail.setText("Try 2x, Fast, or 1200px input limit.");
                    log.setText("OOM: image too large for phone memory.\nFix: choose 2x / Fast / 1200px limit.");
                    progress.setProgress(0);
                    busy = false;
                });
            } catch (Exception e) {
                final String msg = e.getMessage() == null ? e.toString() : e.getMessage();
                ui(() -> {
                    status.setText(msg.equals("Cancelled") ? "Cancelled." : "Failed.");
                    detail.setText(msg.equals("Cancelled") ? "" : "See log.");
                    log.setText((msg.equals("Cancelled") ? "Cancelled by user." : "Error: " + msg) + "\n\nTips: use smaller input limit, lower scale, or Fast mode.");
                    progress.setProgress(0);
                    busy = false;
                });
            }
        });
    }

    private Bitmap decodeScaled(Uri uri, int maxPx) throws Exception {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        InputStream in = getContentResolver().openInputStream(uri);
        BitmapFactory.decodeStream(in, null, o);
        if (in != null) in.close();
        int srcW = o.outWidth, srcH = o.outHeight;
        if (srcW <= 0 || srcH <= 0) throw new RuntimeException("Unsupported image");
        int sample = 1;
        int maxDim = Math.max(srcW, srcH);
        while (maxPx != Integer.MAX_VALUE && maxDim / (sample * 2) >= maxPx) sample *= 2;
        BitmapFactory.Options o2 = new BitmapFactory.Options();
        o2.inSampleSize = sample;
        o2.inPreferredConfig = Bitmap.Config.ARGB_8888;
        InputStream in2 = getContentResolver().openInputStream(uri);
        Bitmap b = BitmapFactory.decodeStream(in2, null, o2);
        if (in2 != null) in2.close();
        if (b == null) return null;
        // EXIF rotation fix
        try {
            InputStream in3 = getContentResolver().openInputStream(uri);
            if (in3 != null) {
                ExifInterface exif = new ExifInterface(in3);
                int orient = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                Matrix m = new Matrix();
                if (orient == ExifInterface.ORIENTATION_ROTATE_90) m.postRotate(90);
                else if (orient == ExifInterface.ORIENTATION_ROTATE_180) m.postRotate(180);
                else if (orient == ExifInterface.ORIENTATION_ROTATE_270) m.postRotate(270);
                else if (orient == ExifInterface.ORIENTATION_FLIP_HORIZONTAL) m.preScale(-1, 1);
                else if (orient == ExifInterface.ORIENTATION_FLIP_VERTICAL) m.preScale(1, -1);
                if (!m.isIdentity()) {
                    Bitmap r = Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
                    if (r != b) { b.recycle(); b = r; }
                }
                in3.close();
            }
        } catch (Exception ignored) {}
        return b;
    }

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
                int r = (p >>> 16) & 255, g = (p >>> 8) & 255, bv = p & 255;
                int br = ((pL>>>16)&255) + ((pR>>>16)&255) + ((pU>>>16)&255) + ((pD>>>16)&255);
                int bg = ((pL>>>8)&255) + ((pR>>>8)&255) + ((pU>>>8)&255) + ((pD>>>8)&255);
                int bb = (pL&255) + (pR&255) + (pU&255) + (pD&255);
                int nr = clamp(r + Math.round(amount * (r - br / 4.0f)));
                int ng = clamp(g + Math.round(amount * (g - bg / 4.0f)));
                int nb = clamp(bv + Math.round(amount * (bv - bb / 4.0f)));
                out[i] = (a << 24) | (nr << 16) | (ng << 8) | nb;
            }
        }
        Bitmap bmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bmap.setPixels(out, 0, w, 0, 0, w, h);
        return bmap;
    }

    private void shareLast() {
        if (lastOutput == null || !lastOutput.exists()) { Toast.makeText(this, "No output yet.", Toast.LENGTH_SHORT).show(); return; }
        try {
            Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", lastOutput);
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType("image/png");
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(send, "Share upscaled image"));
        } catch (Exception e) {
            Toast.makeText(this, "Share failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private static int clamp(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
    private void setProgress(final int p, final String s) { ui(() -> { progress.setProgress(Math.max(0, Math.min(100, p))); status.setText(s); }); }
    private void appendLog(final String s) { ui(() -> log.append("\n" + s)); }
    private void ui(Runnable r) { runOnUiThread(r); }
}
