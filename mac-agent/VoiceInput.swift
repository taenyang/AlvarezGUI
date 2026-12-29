import Foundation
import AVFoundation
import Speech
import Combine

/// Local dictation only. An unfinished transcript must never become a model instruction.
@MainActor
final class VoiceInput: ObservableObject {
    @Published private(set) var listening = false
    @Published private(set) var partial = ""
    @Published private(set) var notice = ""
    private var engine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var recognition: SFSpeechRecognitionTask?
    private var recognizer: SFSpeechRecognizer?
    private var generation = UUID()

    func start(deliver: @escaping @MainActor (String) -> Void) {
        guard !listening else { return }
        let id = UUID()
        generation = id
        listening = true
        notice = "正在检查麦克风与语音识别权限…"
        Task { @MainActor in
            let permission: SFSpeechRecognizerAuthorizationStatus = await withCheckedContinuation { continuation in
                SFSpeechRecognizer.requestAuthorization { status in continuation.resume(returning: status) }
            }
            guard self.generation == id else { return }
            guard permission == .authorized else {
                self.cancel("请在系统设置中允许语音识别。也可在指令框使用系统听写。")
                return
            }
            let granted: Bool = await withCheckedContinuation { continuation in
                AVCaptureDevice.requestAccess(for: .audio) { allowed in continuation.resume(returning: allowed) }
            }
            guard self.generation == id else { return }
            guard granted else { self.cancel("请在系统设置中允许麦克风访问。"); return }
            guard let speech = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN")),
                  speech.isAvailable, speech.supportsOnDeviceRecognition else {
                self.cancel("本机中文识别不可用。请安装中文听写语言包，或在指令框使用系统听写。")
                return
            }
            let audio = AVAudioEngine()
            let node = audio.inputNode
            let format = node.outputFormat(forBus: 0)
            guard format.sampleRate > 0, format.channelCount > 0 else {
                self.cancel("麦克风不可用，请检查系统输入设备。")
                return
            }
            let input = SFSpeechAudioBufferRecognitionRequest()
            input.requiresOnDeviceRecognition = true
            input.shouldReportPartialResults = true
            self.request = input
            self.recognizer = speech
            self.engine = audio
            Self.installTap(node, input, format)
            self.recognition = speech.recognitionTask(with: input) { result, error in
                let text = result?.bestTranscription.formattedString ?? ""
                let final = result?.isFinal == true
                let failed = error != nil
                Task { @MainActor in
                    guard self.generation == id else { return }
                    self.partial = text
                    if final && !text.isEmpty {
                        self.cancel("听写完成。")
                        deliver(text)
                    } else if failed || final {
                        self.cancel("没有识别到完整语音，请重试或使用键盘输入。")
                    }
                }
            }
            do {
                audio.prepare()
                try audio.start()
                self.notice = "中文听写中，点击「结束听写」完成这一句。"
            } catch { self.cancel("麦克风启动失败：" + error.localizedDescription); return }
            try? await Task.sleep(nanoseconds: 55_000_000_000)
            if self.generation == id { self.finish() }
        }
    }

    // The audio render callback must not inherit main-actor isolation.
    private nonisolated static func installTap(_ node: AVAudioInputNode, _ input: SFSpeechAudioBufferRecognitionRequest,
                                               _ format: AVAudioFormat) {
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in input.append(buffer) }
    }

    private func stopAudio() {
        guard let engine else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        self.engine = nil
        request?.endAudio()
    }

    func finish() {
        guard engine != nil else { cancel(); return }
        let id = generation
        stopAudio()
        notice = "正在完成识别…"
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            if self.generation == id { self.cancel("识别超时，未发送指令。") }
        }
    }

    func cancel(_ message: String = "") {
        generation = UUID()
        stopAudio()
        recognition?.cancel()
        recognition = nil
        recognizer = nil
        request = nil
        partial = ""
        listening = false
        notice = message
    }
}
