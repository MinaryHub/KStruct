package io.github.minaryhub.kstruct;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Locale;
import java.util.zip.CRC32;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The results opened last, kept inside the app so that they open again without the messenger
 * they came with. Each is two files: ID.ksr and ID.name (what it was called). The id is the
 * checksum and size of its content, so the same file is kept once.
 */
final class Results {
    static final int KEPT = 12;
    static final long LIMIT = 100L << 20; // bytes, packed: far more than a phone can show

    /** The file is larger than LIMIT. */
    static final class TooBig extends IOException {
        private static final long serialVersionUID = 1L;
    }

    private final File folder;

    Results(File folder) {
        this.folder = folder;
    }

    /** Copies a file into the app and returns its id. */
    synchronized String add(ContentResolver resolver, Uri uri) throws IOException {
        if (!ContentResolver.SCHEME_CONTENT.equals(uri.getScheme())) {
            throw new IOException("not handed over by an app"); // a path could be our own files
        }
        if (!folder.isDirectory() && !folder.mkdirs()) {
            throw new IOException("no folder");
        }
        File copy = new File(folder, "incoming");
        CRC32 sum = new CRC32();
        long size = 0;
        try (InputStream in = resolver.openInputStream(uri);
                OutputStream out = new FileOutputStream(copy)) {
            if (in == null) {
                throw new IOException("nothing to read");
            }
            byte[] piece = new byte[1 << 16];
            for (int n = in.read(piece); n >= 0; n = in.read(piece)) {
                size += n;
                if (size > LIMIT) {
                    throw new TooBig();
                }
                sum.update(piece, 0, n);
                out.write(piece, 0, n);
            }
        } catch (IOException | RuntimeException e) {
            copy.delete();
            throw e;
        }
        String id = String.format(Locale.ROOT, "%08x-%d", sum.getValue(), size);
        File kept = new File(folder, id + ".ksr");
        if (!copy.renameTo(kept)) {
            copy.delete();
            throw new IOException("cannot keep the file");
        }
        kept.setLastModified(System.currentTimeMillis());
        try (OutputStream out = new FileOutputStream(new File(folder, id + ".name"))) {
            out.write(name(resolver, uri).getBytes(StandardCharsets.UTF_8));
        }
        File[] all = newestFirst();
        for (int i = KEPT; i < all.length; i++) {
            forget(id(all[i]));
        }
        return id;
    }

    /** [{id, name, time}], the last one opened first. */
    synchronized JSONArray list() {
        JSONArray out = new JSONArray();
        for (File file : newestFirst()) {
            try {
                out.put(new JSONObject()
                        .put("id", id(file))
                        .put("name", read(new File(folder, id(file) + ".name")))
                        .put("time", file.lastModified()));
            } catch (JSONException e) {
                throw new IllegalStateException(e); // never: the keys are not null
            }
        }
        return out;
    }

    synchronized void forget(String id) {
        File file = file(id);
        if (file != null) {
            file.delete();
            new File(folder, id + ".name").delete();
        }
    }

    /** The kept file, or null. The id may come from a page address: only an id will do. */
    File file(String id) {
        if (!id.matches("[0-9a-f]{8}-[0-9]{1,12}")) {
            return null;
        }
        File file = new File(folder, id + ".ksr");
        return file.isFile() ? file : null;
    }

    private File[] newestFirst() {
        File[] files = folder.listFiles((dir, name) -> name.endsWith(".ksr"));
        if (files == null) {
            return new File[0];
        }
        Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        return files;
    }

    private static String id(File file) {
        return file.getName().replace(".ksr", "");
    }

    private static String read(File file) {
        try (InputStream in = new FileInputStream(file)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] piece = new byte[1024];
            for (int n = in.read(piece); n >= 0; n = in.read(piece)) {
                out.write(piece, 0, n);
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "KStruct";
        }
    }

    /** What the other app calls the file. */
    private static String name(ContentResolver resolver, Uri uri) {
        String[] columns = {OpenableColumns.DISPLAY_NAME};
        try (Cursor row = resolver.query(uri, columns, null, null, null)) {
            if (row != null && row.moveToFirst() && row.getString(0) != null) {
                return row.getString(0);
            }
        } catch (RuntimeException e) {
            // an app that does not answer: the address will do
        }
        String last = uri.getLastPathSegment();
        return last != null ? last : "KStruct";
    }
}
