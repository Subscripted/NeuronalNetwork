package de.lorenz.nn.io;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import de.lorenz.nn.module.Module;
import de.lorenz.nn.tensor.Tensor;
import lombok.SneakyThrows;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;

public final class SafeTensors {

    @SneakyThrows
    public static void save(Module model, Path path) {
        Map<String, Tensor> params = model.namedParameters();
        JsonObject header = new JsonObject();
        long offset = 0;
        for (Map.Entry<String, Tensor> entry : params.entrySet()) {
            String name = entry.getKey();
            Tensor tensor = entry.getValue();
            long size = tensor.size() * 4L;

            JsonArray shape = new JsonArray();
            for (int dim : tensor.getShape()) {
                shape.add(dim);
            }

            JsonArray offsets = new JsonArray();
            offsets.add(offset);
            offsets.add(offset + size);

            JsonObject object = new JsonObject();
            object.addProperty("dtype", "F32");
            object.add("shape", shape);
            object.add("data_offsets", offsets);
            header.add(name, object);

            offset += size;
        }
        JsonObject meta = new JsonObject();
        meta.addProperty("format", "nn-lorenz");
        header.add("__metadata__", meta);

        byte[] json = header.toString().getBytes(StandardCharsets.UTF_8);
        int padded = (json.length + 7) / 8 * 8;
        byte[] headerBytes = Arrays.copyOf(json, padded);
        Arrays.fill(headerBytes, json.length, padded, (byte) ' ');

        ByteBuffer buffer = ByteBuffer.allocate(8 + padded + (int) offset).order(ByteOrder.LITTLE_ENDIAN);
        buffer.putLong(padded);
        buffer.put(headerBytes);

        for (Tensor tensor : params.values()) {
            for (float v : tensor.getData()) {
                buffer.putFloat(v);
            }
        }

        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        Files.write(path, buffer.array());
    }

    public static void load(Module model, Path path) throws IOException {
        ByteBuffer buffer = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);

        long headerSize = buffer.getLong();
        if (headerSize < 0 || headerSize > 100_000_000 || headerSize > buffer.capacity() - 8) {
            throw new IOException("Keine gültige safetensors-Datei, Kopfgröße: " + headerSize);
        }

        byte[] headerBytes = new byte[(int) headerSize];
        buffer.get(headerBytes);
        JsonObject header = JsonParser
                .parseString(new String(headerBytes, StandardCharsets.UTF_8).trim())
                .getAsJsonObject();
        int dataStart = 8 + (int) headerSize;

        for (Map.Entry<String, Tensor> param : model.namedParameters().entrySet()) {
            String name = param.getKey();
            Tensor tensor = param.getValue();

            JsonObject info = header.getAsJsonObject(name);
            if (info == null) {
                throw new IllegalArgumentException("Tensor \"" + name + "\" fehlt in der Datei");
            }

            String dtype = info.get("dtype").getAsString();
            if (!dtype.equals("F32")) {
                throw new IllegalArgumentException("Tensor \"" + name + "\": dtype " + dtype + " wird nicht unterstützt, nur F32");
            }

            JsonArray shapeJson = info.getAsJsonArray("shape");
            int[] fileShape = new int[shapeJson.size()];
            for (int i = 0; i < fileShape.length; i++) {
                fileShape[i] = shapeJson.get(i).getAsInt();
            }
            if (!Arrays.equals(fileShape, tensor.getShape())) {
                throw new IllegalArgumentException("Tensor \"" + name + "\": Datei hat Shape "
                        + Arrays.toString(fileShape) + ", Modell erwartet " + Arrays.toString(tensor.getShape()));
            }

            JsonArray offsets = info.getAsJsonArray("data_offsets");
            long begin = offsets.get(0).getAsLong();
            long end = offsets.get(1).getAsLong();

            long expectedBytes = tensor.size() * 4L;
            if (end - begin != expectedBytes) {
                throw new IllegalArgumentException("Tensor \"" + name + "\": " + (end - begin)
                        + " Bytes in der Datei, erwartet " + expectedBytes);
            }
            if (dataStart + end > buffer.capacity()) {
                throw new IllegalArgumentException("Tensor \"" + name + "\": Daten reichen über das Dateiende hinaus");
            }

            float[] values = new float[tensor.size()];
            for (int i = 0; i < values.length; i++) {
                values[i] = buffer.getFloat(dataStart + (int) begin + i * 4);
            }
            tensor.copyFrom(values);
        }
    }
}
