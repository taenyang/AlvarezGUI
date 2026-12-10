package com.alvarezgui.phone;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Test;

public final class ActionParserTest {
    @Test
    public void normalizedCoordinatesMatchBackendRounding() throws Exception {
        JSONObject tap = new JSONObject().put("type", "tap").put("x", 500).put("y", 999);
        assertEquals("tap", ActionParser.validate(tap));
        assertEquals(540, ActionParser.coordinate(tap, "x", 1080));
        assertEquals(2398, ActionParser.coordinate(tap, "y", 2400));
        assertEquals(0, ActionParser.scale(0, 1080));
        assertThrows(IllegalArgumentException.class, () -> ActionParser.scale(1000, 1080));
    }

    @Test
    public void thoughtIsRetainedForHistoryButUnknownFieldsAreRejected() throws Exception {
        JSONObject home = new JSONObject().put("type", "home").put("thought", "go home");
        assertEquals("home", ActionParser.validate(home));
        home.put("shell", "id");
        assertThrows(JSONException.class, () -> ActionParser.validate(home));
    }

    @Test
    public void rejectsUnknownActionsAndInvalidValues() {
        assertThrows(JSONException.class,
                () -> ActionParser.validate(new JSONObject().put("type", "shell")));
        assertThrows(JSONException.class,
                () -> ActionParser.validate(new JSONObject().put("type", "tap").put("x", -1).put("y", 2)));
        assertThrows(JSONException.class,
                () -> ActionParser.validate(new JSONObject().put("type", "text").put("text", "")));
        assertThrows(JSONException.class,
                () -> ActionParser.validate(new JSONObject().put("type", "wait").put("duration_ms", 0)));
    }

    @Test
    public void supportsFullPublicActionContract() throws Exception {
        String[] actions = {
                "{\"type\":\"swipe\",\"x1\":1,\"y1\":2,\"x2\":3,\"y2\":4}",
                "{\"type\":\"long_press\",\"x\":1,\"y\":2}",
                "{\"type\":\"text\",\"text\":\"hello\"}",
                "{\"type\":\"back\"}", "{\"type\":\"enter\"}",
                "{\"type\":\"wait\"}",
                "{\"type\":\"terminate\",\"reason\":\"done\",\"answer\":\"42\"}"
        };
        for (String action : actions) ActionParser.validate(new JSONObject(action));
    }
}
