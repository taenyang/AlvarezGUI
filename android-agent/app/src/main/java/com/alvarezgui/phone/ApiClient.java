package com.alvarezgui.phone;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.UUID;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class ApiClient {
    static final int TIMEOUT_MS = 120000;
    private ApiClient() {}

    static String validateBaseUrl(String value) throws JSONException {
        try {
            URI uri = URI.create(value.trim());
            boolean https = "https".equalsIgnoreCase(uri.getScheme());
            boolean debugHttp = BuildConfig.DEBUG && "http".equalsIgnoreCase(uri.getScheme());
            if ((!https && !debugHttp) || uri.getHost() == null || uri.getUserInfo() != null
                    || uri.getQuery() != null || uri.getFragment() != null
                    || !(uri.getPath().isEmpty() || uri.getPath().equals("/"))) {
                throw new JSONException("release 包仅支持不带路径的 HTTPS 服务地址");
            }
            String normalized = value.trim();
            return normalized.endsWith("/") ? normalized.substring(0, normalized.length() - 1) : normalized;
        } catch (IllegalArgumentException exc) {
            throw new JSONException("服务地址无效");
        }
    }

    static JSONObject infer(String baseUrl, String token, String model, String instruction,
                            String imageUri, List<JSONObject> history, JSONObject memory, int step) throws Exception {
        String endpoint = validateBaseUrl(baseUrl) + "/api/v1/phone/infer";
        JSONObject payload = new JSONObject();
        payload.put("request_id", "phone-" + UUID.randomUUID());
        payload.put("model_version", model);
        payload.put("instruction", instruction);
        payload.put("image_uri", imageUri);
        payload.put("history", new JSONArray(history));
        if (memory.length() > 0) payload.put("memory", memory);
        payload.put("temperature", 0);
        payload.put("seed", step - 1);
        payload.put("timeout_ms", TIMEOUT_MS);
        JSONObject result = post(endpoint, token, payload);
        ActionParser.validate(result.getJSONObject("action"));
        return result;
    }

    static void executeAction(String endpoint, String token, JSONObject action) throws Exception {
        post(endpoint, token, new JSONObject().put("action", action));
    }

    private static JSONObject post(String endpoint, String token, JSONObject payload) throws Exception {
        HttpURLConnection connection = (HttpURLConnection) new URL(endpoint).openConnection();
        try {
            connection.setRequestMethod("POST");
            connection.setConnectTimeout(15000);
            connection.setReadTimeout(TIMEOUT_MS);
            connection.setDoOutput(true);
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            connection.setRequestProperty("Accept", "application/json");
            connection.setRequestProperty("Authorization", "Bearer " + token);
            byte[] bytes = payload.toString().getBytes(StandardCharsets.UTF_8);
            connection.setFixedLengthStreamingMode(bytes.length);
            try (OutputStream output = connection.getOutputStream()) {
                output.write(bytes);
            }
            int status = connection.getResponseCode();
            InputStream stream = status >= 400 ? connection.getErrorStream() : connection.getInputStream();
            String response = readUtf8(stream, 1024 * 1024);
            if (status != 200) throw new IOException(errorMessage(status, response));
            return new JSONObject(response);
        } finally {
            connection.disconnect();
        }
    }

    private static String errorMessage(int status, String response) {
        try {
            String detail = new JSONObject(response).optString("detail");
            if (!detail.isEmpty()) return "HTTP " + status + ": " + detail;
        } catch (JSONException ignored) {
            // A proxy can return a non-JSON error page; only its status is useful here.
        }
        return "模型服务 HTTP " + status;
    }

    private static String readUtf8(InputStream stream, int limit) throws IOException {
        if (stream == null) return "";
        try (InputStream input = stream; ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int total = 0;
            int count;
            while ((count = input.read(buffer)) != -1) {
                total += count;
                if (total > limit) throw new IOException("模型响应过大");
                output.write(buffer, 0, count);
            }
            return output.toString(StandardCharsets.UTF_8.name());
        }
    }
}
