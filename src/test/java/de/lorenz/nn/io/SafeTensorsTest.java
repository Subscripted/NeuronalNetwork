package de.lorenz.nn.io;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import de.lorenz.nn.module.Linear;
import de.lorenz.nn.module.ReLU;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.tensor.Tensor;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

class SafeTensorsTest {

    @TempDir
    Path dir;      // JUnit legt für jeden Test einen leeren Ordner an und löscht ihn danach

    private static Sequential smallModel() {
        return new Sequential(new Linear(3, 4), new ReLU(), new Linear(4, 2));
    }

    @Test
    @DisplayName("Speichern und Laden ergibt exakt dieselben Gewichte")
    void roundTrip() throws IOException {
        Sequential original = smallModel();
        Path file = dir.resolve("model.safetensors");
        SafeTensors.save(original, file);

        Sequential loaded = smallModel();
        SafeTensors.load(loaded, file);

        for (String name : original.namedParameters().keySet()) {
            assertArrayEquals(original.namedParameters().get(name).getData(),
                    loaded.namedParameters().get(name).getData(), "Tensor " + name);
        }
        Tensor x = Tensor.of(new float[][]{{0.1f, -0.4f, 0.9f}});
        assertArrayEquals(original.forward(x).getData(), loaded.forward(x).getData());
    }

    @Test
    @DisplayName("Dateiformat entspricht der safetensors-Spezifikation")
    void fileFormat() throws IOException {
        Path file = dir.resolve("model.safetensors");
        Sequential model = smallModel();
        SafeTensors.save(model, file);

        ByteBuffer buffer = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        long headerSize = buffer.getLong();
        assertEquals(0, headerSize % 8, "Kopfteil sollte auf 8 Bytes aufgefüllt sein");

        byte[] headerBytes = new byte[(int) headerSize];
        buffer.get(headerBytes);
        String json = new String(headerBytes, StandardCharsets.UTF_8);
        assertTrue(json.startsWith("{"), "Kopfteil muss mit { beginnen");

        JsonObject header = JsonParser.parseString(json.trim()).getAsJsonObject();
        JsonObject w = header.getAsJsonObject("0.weight");
        assertEquals("F32", w.get("dtype").getAsString());
        assertEquals("[3,4]", w.get("shape").toString());
        assertEquals("[0,48]", w.get("data_offsets").toString());

        // Dateigröße = 8 + Kopfteil + alle Werte · 4 Bytes
        int values = model.parameters().stream().mapToInt(Tensor::size).sum();
        assertEquals(8 + headerSize + values * 4L, Files.size(file));
    }

    @Test
    void loadRejectsWrongShape() throws IOException {
        Path file = dir.resolve("model.safetensors");
        SafeTensors.save(smallModel(), file);

        Sequential other = new Sequential(new Linear(3, 8), new ReLU(), new Linear(8, 2));
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> SafeTensors.load(other, file));
        assertTrue(e.getMessage().contains("0.weight"), e.getMessage());
    }

    @Test
    void loadRejectsMissingTensor() throws IOException {
        Path file = dir.resolve("small.safetensors");
        SafeTensors.save(new Sequential(new Linear(3, 4)), file);

        Sequential bigger = new Sequential(new Linear(3, 4), new ReLU(), new Linear(4, 2));
        assertThrows(IllegalArgumentException.class, () -> SafeTensors.load(bigger, file));
    }

    @Test
    void loadRejectsGarbageFile() throws IOException {
        Path file = dir.resolve("garbage.safetensors");
        byte[] junk = new byte[16];
        Arrays.fill(junk, (byte) 0x7F);
        Files.write(file, junk);
        assertThrows(IOException.class, () -> SafeTensors.load(smallModel(), file));
    }

    @Test
    void saveCreatesMissingFolders() {
        Path file = dir.resolve("a/b/c/model.safetensors");
        SafeTensors.save(smallModel(), file);
        assertTrue(Files.exists(file));
    }
}
