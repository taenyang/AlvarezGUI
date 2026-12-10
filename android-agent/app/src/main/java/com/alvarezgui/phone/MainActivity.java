package com.alvarezgui.phone;

import android.app.Activity;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

public final class MainActivity extends Activity {
    private EditText baseUrl;
    private EditText token;
    private EditText model;
    private EditText instruction;
    private EditText maxSteps;
    private TextView status;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private int provisionAttempts;
    private String phoneActionUrl = "";
    private boolean receiverRegistered;
    private final BroadcastReceiver statusReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            status.setText(intent.getStringExtra(AgentAccessibilityService.EXTRA_STATUS));
        }
    };

    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        int padding = dp(20);
        content.setPadding(padding, padding, padding, padding);
        ScrollView root = new ScrollView(this);
        root.addView(content);
        setContentView(root);

        TextView title = new TextView(this);
        title.setText("Alvarez 手机 Agent");
        title.setTextSize(26);
        title.setTextColor(Color.BLACK);
        content.addView(title);
        TextView warning = new TextView(this);
        warning.setText("内网受控测试版。模型在 H800，截图会发送到所填服务；请勿用于支付、账号密码或其他敏感操作。");
        warning.setPadding(0, dp(8), 0, dp(16));
        content.addView(warning);

        SharedPreferences preferences = getPreferences(MODE_PRIVATE);
        baseUrl = input(content, "控制面地址，如 https://phone.example.com", preferences.getString("base_url", ""), true);
        token = input(content, "手机 API Token（仅本次进程保留，不写入磁盘）", "", true);
        token.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        model = input(content, "已上线 H800 的模型版本", preferences.getString("model", ""), true);
        instruction = input(content, "任务指令", preferences.getString("instruction", ""), false);
        instruction.setMinLines(3);
        maxSteps = input(content, "最大步数（1–100）", preferences.getString("max_steps", "30"), true);
        maxSteps.setInputType(InputType.TYPE_CLASS_NUMBER);

        Button accessibility = button(content, "1. 开启无障碍服务");
        accessibility.setOnClickListener(view -> startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)));
        Button start = button(content, "2. 开始任务（3 秒后截图）");
        start.setOnClickListener(view -> {
            phoneActionUrl = "";
            startAgent();
        });
        Button stop = button(content, "停止任务");
        stop.setOnClickListener(view -> {
            AgentAccessibilityService service = AgentAccessibilityService.getInstance();
            if (service != null) service.stopAgent();
        });
        status = new TextView(this);
        status.setTextSize(15);
        status.setPadding(0, dp(16), 0, dp(16));
        status.setTextIsSelectable(true);
        content.addView(status);
        handleProvisioningIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleProvisioningIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        IntentFilter filter = new IntentFilter(AgentAccessibilityService.STATUS_ACTION);
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(statusReceiver, filter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(statusReceiver, filter);
        }
        receiverRegistered = true;
        status.setText(AgentAccessibilityService.lastStatus());
    }

    @Override
    protected void onPause() {
        if (receiverRegistered) unregisterReceiver(statusReceiver);
        receiverRegistered = false;
        super.onPause();
    }

    private void handleProvisioningIntent(Intent intent) {
        if (intent == null) return;
        if (intent.getBooleanExtra("phone_stop", false)) {
            AgentAccessibilityService service = AgentAccessibilityService.getInstance();
            if (service != null) service.stopAgent();
            status.setText("手机 Agent 已停止，可以手动操作");
            intent.removeExtra("phone_stop");
            return;
        }
        if (!intent.getBooleanExtra("phone_provisioned", false)) return;
        if (intent.hasExtra("phone_base_url")) baseUrl.setText(intent.getStringExtra("phone_base_url"));
        phoneActionUrl = intent.getStringExtra("phone_action_url") == null
                ? "" : intent.getStringExtra("phone_action_url");
        if (intent.hasExtra("phone_token")) token.setText(intent.getStringExtra("phone_token"));
        if (intent.hasExtra("phone_model")) model.setText(intent.getStringExtra("phone_model"));
        if (intent.hasExtra("phone_instruction")) instruction.setText(intent.getStringExtra("phone_instruction"));
        maxSteps.setText(String.valueOf(intent.getIntExtra("phone_max_steps", 30)));
        boolean start = intent.getBooleanExtra("phone_start", false);
        intent.removeExtra("phone_start");
        if (start) {
            provisionAttempts = 0;
            status.setText("配置已安全注入，正在等待无障碍服务");
            handler.postDelayed(this::startProvisionedAgent, 500);
        }
    }

    private void startProvisionedAgent() {
        if (AgentAccessibilityService.getInstance() == null && provisionAttempts++ < 20) {
            handler.postDelayed(this::startProvisionedAgent, 500);
            return;
        }
        if (AgentAccessibilityService.getInstance() == null) {
            status.setText("无障碍服务未连接，请检查后重试");
            return;
        }
        startAgent();
    }

    private void startAgent() {
        AgentAccessibilityService service = AgentAccessibilityService.getInstance();
        if (service == null) {
            Toast.makeText(this, "请先开启 Alvarez Agent 无障碍服务", Toast.LENGTH_LONG).show();
            return;
        }
        try {
            String url = ApiClient.validateBaseUrl(baseUrl.getText().toString());
            String secret = token.getText().toString();
            String version = model.getText().toString().trim();
            String goal = instruction.getText().toString().trim();
            int limit = Integer.parseInt(maxSteps.getText().toString().trim());
            if (secret.length() < 32) throw new IllegalArgumentException("手机 API Token 至少 32 个字符");
            if (version.isEmpty() || goal.isEmpty()) throw new IllegalArgumentException("模型版本和任务指令不能为空");
            if (limit < 1 || limit > 100) throw new IllegalArgumentException("最大步数必须为 1–100");
            if (!service.startAgent(url, secret, version, goal, limit, phoneActionUrl)) return;
            getPreferences(MODE_PRIVATE).edit()
                    .putString("base_url", url)
                    .putString("model", version)
                    .putString("instruction", goal)
                    .putString("max_steps", String.valueOf(limit))
                    .apply();
            moveTaskToBack(true);
        } catch (Exception exc) {
            Toast.makeText(this, exc.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private EditText input(LinearLayout parent, String hint, String value, boolean singleLine) {
        TextView label = new TextView(this);
        label.setText(hint);
        label.setPadding(0, dp(12), 0, dp(4));
        parent.addView(label);
        EditText input = new EditText(this);
        input.setText(value);
        input.setSingleLine(singleLine);
        if (singleLine) input.setInputType(InputType.TYPE_CLASS_TEXT);
        parent.addView(input, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        return input;
    }

    private Button button(LinearLayout parent, String text) {
        Button button = new Button(this);
        button.setText(text);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        params.setMargins(0, dp(12), 0, 0);
        parent.addView(button, params);
        return button;
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
