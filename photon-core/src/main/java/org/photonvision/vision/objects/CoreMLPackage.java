/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

package org.photonvision.vision.objects;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.zip.ZipFile;

/** Read one compressed Apple model package into an empty, private directory. */
final class CoreMLPackage {
    private static final int MAX_ENTRIES = 4096;
    private static final long MAX_BYTES = 512L << 20;

    private CoreMLPackage() {}

    static void unpack(Path path, Path root) throws IOException {
        try (var zip = new ZipFile(path.toFile())) {
            if (zip.size() > MAX_ENTRIES) throw new IOException("Too many package entries");
            var manifests =
                    zip.stream()
                            .map(entry -> entry.getName())
                            .filter(
                                    name ->
                                            name.equals("Manifest.json")
                                                    || name.endsWith(".mlpackage/Manifest.json"))
                            .toList();
            if (manifests.size() != 1)
                throw new IOException("Expected one Core ML package manifest");
            String manifest = manifests.getFirst();
            String prefix = manifest.substring(0, manifest.length() - "Manifest.json".length());
            long remaining = MAX_BYTES;
            var buffer = new byte[65536];
            for (var entries = zip.entries(); entries.hasMoreElements(); ) {
                var entry = entries.nextElement();
                if (entry.isDirectory() || !entry.getName().startsWith(prefix)) continue;
                var name = entry.getName().substring(prefix.length());
                if (!name.equals("Manifest.json") && !name.startsWith("Data/")) continue;
                Path destination = root.resolve(name).normalize();
                if (!destination.startsWith(root) || !root.resolve(name).equals(destination))
                    throw new IOException("Invalid package path");
                Files.createDirectories(destination.getParent());
                try (var in = zip.getInputStream(entry);
                        var out =
                                Files.newOutputStream(destination, StandardOpenOption.CREATE_NEW)) {
                    int n;
                    while ((n = in.read(buffer)) >= 0) {
                        remaining -= n;
                        if (remaining < 0) throw new IOException("Core ML package exceeds 512 MiB");
                        out.write(buffer, 0, n);
                    }
                }
            }
        }
    }
}
