package com.alvarezgui.phone;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Path;
import android.hardware.HardwareBuffer;
import android.os.Bundle;
import android.util.Base64;
import android.util.Log;
import android.view.Display;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.json.JSONObject;

public final class AgentAccessibilityService extends AccessibilityService {
    static final String STATUS_ACTION = "com.alvarezgui.phone.STATUS";
    static final String EXTRA_STATUS = "status";
    private static volatile AgentAccessibilityService instance;
    private static final String TAG = "AlvarezAgent";
    private static volatile String lastStatus = "请先开启 Alvarez Agent 无障碍服务";

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private volatile boolean running;
    private volatile int generation;

    static AgentAccessibilityService getInstance() {
        return instance;
    }

    static String lastStatus() {
        return lastStatus;
    }

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        instance = this;
        if (lastStatus.equals("请先开启 Alvarez Agent 无障碍服务")) {
            sendStatus("无障碍已连接，可以开始任务");
        }
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        // Screenshots are pulled once per model step; no event stream is retained.
    }

    @Override
    public void onInterrupt() {
        stopAgent();
    }

    @Override
    public boolean onUnbind(Intent intent) {
        stopAgent();
        instance = null;
        return false;
    }

    @Override
    public void onDestroy() {
        stopAgent();
        worker.shutdownNow();
        instance = null;
        super.onDestroy();
    }

    synchronized boolean startAgent(String baseUrl, String token, String model, String instruction, int maxSteps,
                                    String actionUrl) {
        if (running) {
            sendStatus("任务已在运行");
            return false;
        }
        running = true;
        int id = ++generation;
        worker.execute(() -> runAgent(id, baseUrl, token, model, instruction, maxSteps, actionUrl));
        return true;
    }

    synchronized void stopAgent() {
        generation++;
        if (running) {
            running = false;
            sendStatus("已停止；进行中的网络请求返回后不会执行动作");
        }
    }

    private boolean active(int id) {
        return running && generation == id;
    }

    private void runAgent(int id, String baseUrl, String token, String model, String instruction, int maxSteps,
                          String actionUrl) {
        List<JSONObject> history = new ArrayList<>();
        JSONObject memory = new JSONObject();
        try {
            sendStatus("任务将在 3 秒后开始，请切到目标应用");
            if (!sleep(3000, id)) return;
            for (int step = 1; step <= maxSteps && active(id); step++) {
                if (ownAppIsForeground()) {
                    sendStatus("配置页已打开，已停止以保护地址和 token");
                    return;
                }
                Bitmap frame = takeScreenshot();
                int width = frame.getWidth();
                int height = frame.getHeight();
                String imageUri = jpegDataUri(frame);
                JSONObject result = ApiClient.infer(
                        baseUrl, token, model, instruction, imageUri, history, memory, step);
                JSONObject action = result.getJSONObject("action");
                if (!active(id)) return;
                String type = ActionParser.validate(action);
                Log.i(TAG, "step " + step + " action=" + logSummary(action));
                sendStatus("第 " + step + "/" + maxSteps + " 步：" + summary(action));
                if (type.equals("terminate")) {
                    String answer = action.optString("answer");
                    sendStatus(answer.isEmpty() ? "模型已结束任务" : "完成：" + answer);
                    return;
                }
                execute(action, type, width, height, id, actionUrl, token);
                if (result.has("memory_after")) memory = result.getJSONObject("memory_after");
                history.add(new JSONObject(action.toString()));
                if (history.size() > 16) history.remove(0);
                if (!sleep(500, id)) return;
            }
            if (active(id)) sendStatus("已达到最大步数，自动停止");
        } catch (Exception exc) {
            if (active(id)) sendStatus("已停止：" + safeMessage(exc));
        } finally {
            if (generation == id) running = false;
        }
    }

    private boolean ownAppIsForeground() {
        AccessibilityNodeInfo root = getRootInActiveWindow();
        return root != null && getPackageName().equals(String.valueOf(root.getPackageName()));
    }

    private Bitmap takeScreenshot() throws Exception {
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<Bitmap> result = new AtomicReference<>();
        AtomicReference<String> error = new AtomicReference<>();
        takeScreenshot(Display.DEFAULT_DISPLAY, getMainExecutor(), new TakeScreenshotCallback() {
            @Override
            public void onSuccess(ScreenshotResult screenshot) {
                HardwareBuffer buffer = screenshot.getHardwareBuffer();
                Bitmap hardware = null;
                try {
                    hardware = Bitmap.wrapHardwareBuffer(buffer, screenshot.getColorSpace());
                    if (hardware == null) throw new IllegalStateException("empty screenshot bitmap");
                    Bitmap copy = hardware.copy(Bitmap.Config.ARGB_8888, false);
                    if (copy == null) throw new IllegalStateException("could not copy screenshot");
                    result.set(copy);
                } catch (Exception exc) {
                    error.set(safeMessage(exc));
                } finally {
                    if (hardware != null) hardware.recycle();
                    buffer.close();
                    latch.countDown();
                }
            }

            @Override
            public void onFailure(int errorCode) {
                error.set("截图失败，错误码 " + errorCode + "；页面可能禁止截图");
                latch.countDown();
            }
        });
        if (!latch.await(30, TimeUnit.SECONDS)) throw new IllegalStateException("截图超时");
        if (error.get() != null) throw new IllegalStateException(error.get());
        return result.get();
    }

    private static String jpegDataUri(Bitmap bitmap) throws Exception {
        try {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 85, output)) {
                throw new IllegalStateException("截图编码失败");
            }
            byte[] bytes = output.toByteArray();
            if (bytes.length > 8 * 1024 * 1024) throw new IllegalStateException("截图超过 8 MiB");
            return "data:image/jpeg;base64," + Base64.encodeToString(bytes, Base64.NO_WRAP);
        } finally {
            bitmap.recycle();
        }
    }

    private void execute(JSONObject action, String type, int width, int height, int id,
                         String actionUrl, String token) throws Exception {
        if (!actionUrl.isEmpty() && !type.equals("wait")) {
            ApiClient.executeAction(actionUrl, token, action);
            return;
        }
        switch (type) {
            case "tap": {
                Path path = new Path();
                path.moveTo(ActionParser.coordinate(action, "x", width),
                        ActionParser.coordinate(action, "y", height));
                gesture(path, 50);
                return;
            }
            case "swipe": {
                Path path = new Path();
                path.moveTo(ActionParser.coordinate(action, "x1", width),
                        ActionParser.coordinate(action, "y1", height));
                path.lineTo(ActionParser.coordinate(action, "x2", width),
                        ActionParser.coordinate(action, "y2", height));
                gesture(path, ActionParser.duration(action, 300, 1, 60000));
                return;
            }
            case "long_press": {
                Path path = new Path();
                path.moveTo(ActionParser.coordinate(action, "x", width),
                        ActionParser.coordinate(action, "y", height));
                gesture(path, ActionParser.duration(action, 1000, 500, 10000));
                return;
            }
            case "text": {
                AccessibilityNodeInfo input = textInput();
                if (input == null) {
                    sendStatus("未找到可输入的文本框，已跳过文本动作");
                } else if (!input.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT,
                        textArguments(action.getString("text")))) {
                    sendStatus("文本框拒绝输入，继续下一步");
                }
                return;
            }
            case "enter": {
                AccessibilityNodeInfo input = textInput();
                if (input == null || !input.performAction(
                        AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId())) {
                    sendStatus("当前文本框不支持回车，已跳过");
                }
                return;
            }
            case "back":
                if (!performGlobalAction(GLOBAL_ACTION_BACK)) throw new IllegalStateException("返回操作失败");
                return;
            case "home":
                if (!performGlobalAction(GLOBAL_ACTION_HOME)) throw new IllegalStateException("主页操作失败");
                return;
            case "wait":
                sleep(ActionParser.duration(action, 1000, 1, 120000), id);
                return;
            default:
                throw new IllegalStateException("不支持的动作 " + type);
        }
    }

    private AccessibilityNodeInfo textInput() {
        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root == null) return null;
        AccessibilityNodeInfo focus = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
        if (focus == null) focus = findEditable(root);
        if (focus != null && !focus.isFocused()) focus.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
        return focus;
    }

    private static AccessibilityNodeInfo findEditable(AccessibilityNodeInfo node) {
        if (node.isEditable() && node.isVisibleToUser()) return node;
        for (int index = 0; index < node.getChildCount(); index++) {
            AccessibilityNodeInfo child = node.getChild(index);
            if (child == null) continue;
            AccessibilityNodeInfo match = findEditable(child);
            if (match != null) return match;
        }
        return null;
    }

    private static Bundle textArguments(String text) {
        Bundle arguments = new Bundle();
        arguments.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
        return arguments;
    }

    private void gesture(Path path, long durationMs) throws Exception {
        CountDownLatch latch = new CountDownLatch(1);
        AtomicBoolean completed = new AtomicBoolean();
        GestureDescription gesture = new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(path, 0, durationMs))
                .build();
        boolean dispatched = dispatchGesture(gesture, new GestureResultCallback() {
            @Override
            public void onCompleted(GestureDescription gestureDescription) {
                completed.set(true);
                latch.countDown();
            }

            @Override
            public void onCancelled(GestureDescription gestureDescription) {
                latch.countDown();
            }
        }, null);
        if (!dispatched) throw new IllegalStateException("系统拒绝手势");
        if (!latch.await(durationMs + 10000, TimeUnit.MILLISECONDS) || !completed.get()) {
            throw new IllegalStateException("手势被取消或超时");
        }
    }

    private boolean sleep(long milliseconds, int id) {
        long deadline = System.currentTimeMillis() + milliseconds;
        while (active(id)) {
            long remaining = deadline - System.currentTimeMillis();
            if (remaining <= 0) return true;
            try {
                Thread.sleep(Math.min(remaining, 200));
            } catch (InterruptedException exc) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        return false;
    }

    private void sendStatus(String status) {
        lastStatus = status;
        Intent intent = new Intent(STATUS_ACTION);
        intent.setPackage(getPackageName());
        intent.putExtra(EXTRA_STATUS, status);
        sendBroadcast(intent);
    }

    private static String logSummary(JSONObject action) throws org.json.JSONException {
        JSONObject copy = new JSONObject(action.toString());
        copy.remove("thought");
        copy.remove("text");
        copy.remove("answer");
        return copy.toString();
    }

    private static String summary(JSONObject action) throws org.json.JSONException {
        JSONObject copy = new JSONObject(action.toString());
        copy.remove("thought");
        String value = copy.toString();
        return value.length() > 400 ? value.substring(0, 400) : value;
    }

    private static String safeMessage(Exception exc) {
        String message = exc.getMessage();
        String value = message == null || message.trim().isEmpty() ? exc.getClass().getSimpleName() : message;
        return value.length() > 500 ? value.substring(0, 500) : value;
    }
}
