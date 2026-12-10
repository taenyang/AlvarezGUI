package com.alvarezgui.phone;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Set;
import org.json.JSONException;
import org.json.JSONObject;

/** Client-side validation matching action.py before any gesture reaches the device. */
final class ActionParser {
    private ActionParser() {}

    static String validate(JSONObject action) throws JSONException {
        if (action == null) throw new JSONException("action must be an object");
        String type = action.getString("type");
        Set<String> fields;
        switch (type) {
            case "tap":
                fields = fields("x", "y");
                coordinate(action, "x", 1000);
                coordinate(action, "y", 1000);
                break;
            case "swipe":
                fields = fields("x1", "y1", "x2", "y2", "duration_ms");
                for (String key : Arrays.asList("x1", "y1", "x2", "y2")) coordinate(action, key, 1000);
                duration(action, 300, 1, 60000);
                break;
            case "text":
                fields = fields("text");
                String text = action.getString("text");
                if (text.isEmpty() || text.length() > 4096) throw new JSONException("invalid text length");
                break;
            case "back":
            case "home":
            case "enter":
                fields = fields();
                break;
            case "long_press":
                fields = fields("x", "y", "duration_ms");
                coordinate(action, "x", 1000);
                coordinate(action, "y", 1000);
                duration(action, 1000, 500, 10000);
                break;
            case "wait":
                fields = fields("duration_ms");
                duration(action, 1000, 1, 120000);
                break;
            case "terminate":
                fields = fields("reason", "answer");
                if (action.has("reason") && action.getString("reason").isEmpty()) {
                    throw new JSONException("empty termination reason");
                }
                if (action.has("answer") && action.getString("answer").length() > 2000) {
                    throw new JSONException("answer is too long");
                }
                break;
            default:
                throw new JSONException("unsupported action type: " + type);
        }
        fields.add("type");
        fields.add("thought");
        Iterator<String> keys = action.keys();
        while (keys.hasNext()) {
            String key = keys.next();
            if (!fields.contains(key)) throw new JSONException("unexpected field: " + key);
        }
        if (action.has("thought") && !(action.get("thought") instanceof String)) {
            throw new JSONException("thought must be a string");
        }
        return type;
    }

    static int coordinate(JSONObject action, String key, int limit) throws JSONException {
        int value = integer(action, key);
        if (value < 0 || value >= 1000) throw new JSONException(key + " is outside the normalized screen");
        return scale(value, limit);
    }

    static int scale(int value, int limit) {
        if (value < 0 || value >= 1000 || limit <= 0) throw new IllegalArgumentException("coordinate out of range");
        return Math.min(limit - 1, (int) Math.rint(value * (double) limit / 1000.0));
    }

    static int duration(JSONObject action, int fallback, int min, int max) throws JSONException {
        int value = action.has("duration_ms") ? integer(action, "duration_ms") : fallback;
        if (value < min || value > max) throw new JSONException("duration out of range");
        return value;
    }

    private static int integer(JSONObject action, String key) throws JSONException {
        Object value = action.get(key);
        if (!(value instanceof Number)) throw new JSONException(key + " must be an integer");
        double decimal = ((Number) value).doubleValue();
        int integer = ((Number) value).intValue();
        if (decimal != integer) throw new JSONException(key + " must be an integer");
        return integer;
    }

    private static Set<String> fields(String... names) {
        return new HashSet<>(Arrays.asList(names));
    }
}
