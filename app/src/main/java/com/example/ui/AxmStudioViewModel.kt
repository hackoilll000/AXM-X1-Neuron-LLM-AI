package com.example.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.data.ModelRepository
import com.example.data.StoredModelInfo
import com.example.engine.AxmModel
import com.example.engine.AxmqCodec
import com.example.engine.ChatTemplate
import com.example.engine.DType
import com.example.engine.DoctorReport
import com.example.engine.GgufCodec
import com.example.engine.HardwareDoctor
import com.example.engine.InferenceEngine
import com.example.engine.InferenceTelemetry
import com.example.engine.SamplerConfig
import com.example.engine.Secret
import com.example.engine.StreamEvent
import com.example.engine.TrainConfig
import com.example.engine.TrainStepLog
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class StudioTab(val label: String) {
    CHAT("Chat"),
    TRAIN("Train"),
    MODELS("Models"),
    DOCTOR("Doctor"),
}

data class ChatMessage(
    val id: Long,
    val isUser: Boolean,
    val content: String,
    val telemetry: InferenceTelemetry? = null,
    val isStreaming: Boolean = false,
)

data class ConversionSummary(
    val sourceLabel: String,
    val targetLabel: String,
    val targetQuant: DType,
    val sourceBytes: Long,
    val targetBytes: Long,
    val parity: GgufCodec.ParityReport,
    val savedFileName: String,
)

data class StudioUiState(
    val activeTab: StudioTab = StudioTab.CHAT,
    val isBootstrapping: Boolean = true,
    val statusBanner: String? = null,
    val errorBanner: String? = null,
    val loadedModel: AxmModel? = null,
    val savedModels: List<StoredModelInfo> = emptyList(),
    // Chat state
    val messages: List<ChatMessage> = emptyList(),
    val promptDraft: String = "",
    val systemPrompt: String = "Offline systems assistant running on-device.",
    val chatTemplate: ChatTemplate = ChatTemplate.AXM_CHAT,
    val samplerConfig: SamplerConfig = SamplerConfig(temperature = 0.7f, topK = 40, topP = 0.9f, minP = 0.05f, repetitionPenalty = 1.1f, seed = 42L),
    val maxTokens: Int = 64,
    val isGenerating: Boolean = false,
    val lastTelemetry: InferenceTelemetry? = null,
    val showSamplerSheet: Boolean = false,
    // Trainer state
    val corpusPreview: String = "",
    val corpusBytes: Int = 0,
    val trainSteps: Int = 120,
    val trainDim: Int = 64,
    val trainLayers: Int = 2,
    val trainQuant: DType = DType.Q8_0,
    val isTraining: Boolean = false,
    val trainLogs: List<TrainStepLog> = emptyList(),
    val trainElapsedMs: Long = 0L,
    val lastExportFiles: Pair<String, String>? = null,
    // Converter / Inspector state
    val isConverting: Boolean = false,
    val conversionSummary: ConversionSummary? = null,
    val inspectJsonMode: Boolean = false,
    // Doctor state
    val doctorReport: DoctorReport? = null,
)

class AxmStudioViewModel(application: Application) : AndroidViewModel(application) {
    private val repo = ModelRepository(application.applicationContext)
    private val _state = MutableStateFlow(StudioUiState())
    val state: StateFlow<StudioUiState> = _state.asStateFlow()

    private var engine: InferenceEngine? = null
    private var genJob: Job? = null
    private var trainJob: Job? = null
    private val cancelTrainFlag = AtomicBoolean(false)
    private var msgSeq = 1L

    init {
        bootstrap()
    }

    private fun bootstrap() {
        viewModelScope.launch {
            val doctor = HardwareDoctor.inspect(getApplication())
            val corpus = withContext(Dispatchers.IO) { repo.loadBundledCorpus() }
            val existing = withContext(Dispatchers.IO) { repo.listSavedModels() }

            _state.update {
                it.copy(
                    doctorReport = doctor,
                    corpusPreview = corpus.take(480),
                    corpusBytes = corpus.toByteArray(Charsets.UTF_8).size,
                    savedModels = existing,
                )
            }

            if (existing.isNotEmpty()) {
                runCatching { repo.loadModelFile(existing.first().path) }
                    .onSuccess { m -> attachModel(m, "Loaded ${existing.first().fileName}") }
            } else {
                // Train a fast real starter model on device with row-aligned dim=64 for Q8_0/Q4_0
                val starterCfg = TrainConfig(
                    modelName = "axm-x1-starter",
                    dim = 64,
                    hiddenDim = 128,
                    nLayers = 2,
                    nHeads = 4,
                    nKvHeads = 4,
                    seqLen = 32,
                    vocabTarget = 296,
                    steps = 80,
                    learningRate = 1.0e-2f,
                    exportQuant = DType.Q8_0,
                    logEvery = 20,
                )
                val res = repo.trainQuickStarter(
                    corpus = corpus,
                    cfg = starterCfg,
                    onProgress = { log ->
                        _state.update { s -> s.copy(trainLogs = s.trainLogs + log, trainElapsedMs = log.elapsedMs) }
                    },
                    isCancelled = { false },
                )
                repo.saveModelBytes("axm-x1-starter-q8_0.axmq", res.axmqBytes)
                repo.saveModelBytes("axm-x1-starter-q8_0.axmckpt", res.axmqBytes)
                repo.saveModelBytes("axm-x1-starter.axmtok", res.axmtokBytes)
                repo.saveModelBytes("axm-x1-starter-q8_0.gguf", res.ggufBytes)
                val refreshed = withContext(Dispatchers.IO) { repo.listSavedModels() }
                _state.update {
                    it.copy(
                        savedModels = refreshed,
                        lastExportFiles = "axm-x1-starter-q8_0.axmq" to "axm-x1-starter-q8_0.gguf",
                    )
                }
                attachModel(res.model, "Ready — trained AXM-X1 starter offline (loss ${"%.2f".format(res.initialLoss)} -> ${"%.2f".format(res.finalLoss)})")
            }

            _state.update { it.copy(isBootstrapping = false) }
        }
    }

    private fun attachModel(model: AxmModel, banner: String) {
        genJob?.cancel()
        engine?.release()
        engine = InferenceEngine(model)
        _state.update {
            it.copy(
                loadedModel = model,
                statusBanner = banner,
                errorBanner = null,
            )
        }
    }

    override fun onCleared() {
        genJob?.cancel()
        cancelTrainFlag.set(true)
        engine?.release()
        engine = null
        super.onCleared()
    }

    fun selectTab(tab: StudioTab) = _state.update { it.copy(activeTab = tab) }
    fun updatePrompt(text: String) = _state.update { it.copy(promptDraft = text) }
    fun updateSystemPrompt(text: String) = _state.update { it.copy(systemPrompt = text) }
    fun updateTemplate(template: ChatTemplate) = _state.update { it.copy(chatTemplate = template) }
    fun updateSampler(cfg: SamplerConfig) = _state.update { it.copy(samplerConfig = cfg) }
    fun updateMaxTokens(tokens: Int) = _state.update { it.copy(maxTokens = tokens.coerceIn(16, 128)) }
    fun setSamplerSheetVisible(visible: Boolean) = _state.update { it.copy(showSamplerSheet = visible) }
    fun updateTrainSteps(steps: Int) = _state.update { it.copy(trainSteps = steps.coerceIn(20, 400)) }
    fun updateTrainDim(dim: Int) = _state.update { it.copy(trainDim = dim) }
    fun updateTrainLayers(layers: Int) = _state.update { it.copy(trainLayers = layers) }
    fun updateTrainQuant(quant: DType) = _state.update { it.copy(trainQuant = quant) }
    fun toggleInspectJson() = _state.update { it.copy(inspectJsonMode = !it.inspectJsonMode) }
    fun dismissBanners() = _state.update { it.copy(statusBanner = null, errorBanner = null) }

    fun sendMessage(overridePrompt: String? = null) {
        val raw = (overridePrompt ?: _state.value.promptDraft).trim()
        if (raw.isEmpty() || _state.value.isGenerating) return
        val activeEngine = engine ?: run {
            _state.update { it.copy(errorBanner = "Load or train a model first.") }
            return
        }

        // Slash commands matching axm-ai chat CLI
        if (raw.startsWith("/")) {
            handleSlashCommand(raw)
            _state.update { it.copy(promptDraft = "") }
            return
        }

        val secretPrompt = Secret.wrap(raw)
        val userMsg = ChatMessage(id = msgSeq++, isUser = true, content = raw)
        val assistantId = msgSeq++
        val placeholder = ChatMessage(id = assistantId, isUser = false, content = "", isStreaming = true)

        _state.update {
            it.copy(
                messages = it.messages + userMsg + placeholder,
                promptDraft = "",
                isGenerating = true,
                errorBanner = null,
            )
        }

        val snap = _state.value
        genJob?.cancel()
        genJob = viewModelScope.launch(Dispatchers.Default) {
            try {
                activeEngine.generateStream(
                    secretPrompt = secretPrompt,
                    systemPrompt = snap.systemPrompt,
                    template = snap.chatTemplate,
                    maxTokens = snap.maxTokens,
                    samplerConfig = snap.samplerConfig,
                ).collect { ev ->
                    when (ev) {
                        is StreamEvent.Token -> {
                            _state.update { s ->
                                val updated = s.messages.map { m ->
                                    if (m.id == assistantId) m.copy(content = m.content + ev.text, telemetry = ev.telemetry)
                                    else m
                                }
                                s.copy(messages = updated, lastTelemetry = ev.telemetry)
                            }
                        }
                        is StreamEvent.Done -> {
                            _state.update { s ->
                                val updated = s.messages.map { m ->
                                    if (m.id == assistantId) m.copy(isStreaming = false, telemetry = ev.telemetry)
                                    else m
                                }
                                s.copy(messages = updated, isGenerating = false, lastTelemetry = ev.telemetry)
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                _state.update { s ->
                    val updated = s.messages.map { m ->
                        if (m.id == assistantId) m.copy(isStreaming = false, content = m.content.ifEmpty { "[Stopped]" })
                        else m
                    }
                    s.copy(messages = updated, isGenerating = false)
                }
            }
        }
    }

    fun stopGeneration() {
        genJob?.cancel()
        _state.update { s ->
            s.copy(
                isGenerating = false,
                messages = s.messages.map { if (it.isStreaming) it.copy(isStreaming = false) else it },
            )
        }
    }

    fun clearChat() {
        genJob?.cancel()
        _state.update { it.copy(messages = emptyList(), isGenerating = false, statusBanner = "Chat history cleared.") }
    }

    private fun handleSlashCommand(cmd: String) {
        when {
            cmd.equals("/reset", ignoreCase = true) -> clearChat()
            cmd.equals("/stats", ignoreCase = true) -> {
                val m = _state.value.loadedModel
                val t = _state.value.lastTelemetry
                val summary = buildString {
                    appendLine("Model: ${m?.config?.name ?: "none"} (${m?.sourceFormat ?: "-"} / ${m?.config?.quantType?.label ?: "-"})")
                    appendLine("Params: ${m?.totalParameters ?: 0} | Tensors: ${m?.tensors?.size ?: 0}")
                    if (t != null) {
                        appendLine("TTFT: ${"%.1f".format(t.ttftMs)} ms | Prefill: ${"%.1f".format(t.prefillTokPerSec)} tok/s | Decode: ${"%.1f".format(t.decodeTokPerSec)} tok/s")
                    }
                    append("Privacy: Secret<String> isolated · 0 INTERNET permission")
                }
                _state.update {
                    it.copy(messages = it.messages + ChatMessage(id = msgSeq++, isUser = false, content = summary))
                }
            }
            cmd.startsWith("/system ", ignoreCase = true) -> {
                val sys = cmd.removePrefix("/system ").trim()
                _state.update { it.copy(systemPrompt = sys, statusBanner = "System prompt updated.") }
            }
            else -> {
                _state.update {
                    it.copy(statusBanner = "Slash commands: /reset, /stats, /system <text>")
                }
            }
        }
    }

    fun startTraining() {
        if (_state.value.isTraining) return
        val s = _state.value
        cancelTrainFlag.set(false)
        _state.update { it.copy(isTraining = true, trainLogs = emptyList(), trainElapsedMs = 0L, errorBanner = null, statusBanner = null) }

        trainJob = viewModelScope.launch {
            try {
                val corpus = withContext(Dispatchers.IO) { repo.loadBundledCorpus() }
                val tag = "d${s.trainDim}-l${s.trainLayers}-${s.trainQuant.label.lowercase()}"
                val cfg = TrainConfig(
                    modelName = "axm-x1-$tag",
                    dim = s.trainDim,
                    hiddenDim = s.trainDim * 2,
                    nLayers = s.trainLayers,
                    nHeads = 4,
                    nKvHeads = 4,
                    seqLen = 32,
                    vocabTarget = 300,
                    steps = s.trainSteps,
                    learningRate = 8e-3f,
                    exportQuant = s.trainQuant,
                    logEvery = (s.trainSteps / 12).coerceAtLeast(10),
                )
                val res = repo.trainQuickStarter(
                    corpus = corpus,
                    cfg = cfg,
                    onProgress = { log ->
                        _state.update { cur -> cur.copy(trainLogs = cur.trainLogs + log, trainElapsedMs = log.elapsedMs) }
                    },
                    isCancelled = { cancelTrainFlag.get() },
                )
                val axmqName = "axm-x1-$tag.axmq"
                val ggufName = "axm-x1-$tag.gguf"
                repo.saveModelBytes(axmqName, res.axmqBytes)
                repo.saveModelBytes("axm-x1-$tag.axmckpt", res.axmqBytes)
                repo.saveModelBytes("axm-x1-$tag.axmtok", res.axmtokBytes)
                repo.saveModelBytes(ggufName, res.ggufBytes)
                val refreshed = withContext(Dispatchers.IO) { repo.listSavedModels() }
                _state.update {
                    it.copy(
                        isTraining = false,
                        savedModels = refreshed,
                        trainElapsedMs = res.totalElapsedMs,
                        lastExportFiles = axmqName to ggufName,
                    )
                }
                attachModel(res.model, "Trained & exported $axmqName + $ggufName (loss ${"%.2f".format(res.initialLoss)} -> ${"%.2f".format(res.finalLoss)})")
            } catch (e: Exception) {
                _state.update { it.copy(isTraining = false, errorBanner = "Training failed: ${e.message}") }
            }
        }
    }

    fun cancelTraining() {
        cancelTrainFlag.set(true)
        _state.update { it.copy(statusBanner = "Cancelling training...") }
    }

    fun loadSavedModel(info: StoredModelInfo) {
        viewModelScope.launch {
            runCatching { repo.loadModelFile(info.path) }
                .onSuccess { m -> attachModel(m, "Loaded ${info.fileName} (${m.sourceFormat})") }
                .onFailure { e -> _state.update { it.copy(errorBanner = "Failed to load: ${e.message}") } }
        }
    }

    fun deleteSavedModel(info: StoredModelInfo) {
        viewModelScope.launch(Dispatchers.IO) {
            repo.deleteModel(info.fileName)
            val refreshed = repo.listSavedModels()
            _state.update { it.copy(savedModels = refreshed, statusBanner = "Deleted ${info.fileName}") }
        }
    }

    fun convertActiveModel(targetFormat: String, targetQuant: DType) {
        val current = _state.value.loadedModel ?: return
        if (_state.value.isConverting) return
        _state.update { it.copy(isConverting = true, errorBanner = null) }

        viewModelScope.launch {
            try {
                val outBytes = repo.encodeModel(current, targetFormat, targetQuant)
                val decoded = withContext(Dispatchers.Default) {
                    if (targetFormat.equals("GGUF", true)) GgufCodec.decode(outBytes) else AxmqCodec.decode(outBytes)
                }
                val threshold = when (targetQuant) {
                    DType.F32 -> 1e-6f
                    DType.F16 -> 5e-3f
                    DType.Q8_0 -> 5e-2f
                    DType.Q4_0 -> 0.5f
                }
                val parity = withContext(Dispatchers.Default) {
                    GgufCodec.compareParity(current, decoded, threshold)
                }
                val ext = if (targetFormat.equals("GGUF", true)) "gguf" else "axmq"
                val fileName = "${current.config.name}-${targetQuant.label.lowercase()}.$ext"
                repo.saveModelBytes(fileName, outBytes)
                val refreshed = withContext(Dispatchers.IO) { repo.listSavedModels() }
                _state.update {
                    it.copy(
                        isConverting = false,
                        savedModels = refreshed,
                        conversionSummary = ConversionSummary(
                            sourceLabel = "${current.sourceFormat} (${current.config.quantType.label})",
                            targetLabel = decoded.sourceFormat,
                            targetQuant = targetQuant,
                            sourceBytes = current.totalWeightBytes,
                            targetBytes = outBytes.size.toLong(),
                            parity = parity,
                            savedFileName = fileName,
                        ),
                        statusBanner = "Converted & verified $fileName (max diff ${"%.5f".format(parity.maxAbsDiff)})",
                    )
                }
            } catch (e: Exception) {
                _state.update { it.copy(isConverting = false, errorBanner = "Conversion failed: ${e.message}") }
            }
        }
    }

    fun importFromSaf(uri: Uri, displayName: String?) {
        viewModelScope.launch {
            runCatching { repo.importModelFromUri(uri, displayName) }
                .onSuccess { (file, model) ->
                    val refreshed = withContext(Dispatchers.IO) { repo.listSavedModels() }
                    _state.update { it.copy(savedModels = refreshed) }
                    attachModel(model, "Imported ${file.name} (${model.sourceFormat}, SHA-256 verified)")
                }
                .onFailure { e ->
                    _state.update { it.copy(errorBanner = "Import error: ${e.message}") }
                }
        }
    }

    fun exportActiveModelToSaf(uri: Uri, format: String) {
        val model = _state.value.loadedModel ?: return
        viewModelScope.launch {
            runCatching {
                val bytes = repo.encodeModel(model, format, model.config.quantType)
                repo.exportModelToUri(uri, bytes)
            }.onSuccess {
                _state.update { it.copy(statusBanner = "Exported ${model.config.name} as $format") }
            }.onFailure { e ->
                _state.update { it.copy(errorBanner = "Export failed: ${e.message}") }
            }
        }
    }

    fun refreshDoctor() {
        val report = HardwareDoctor.inspect(getApplication())
        _state.update { it.copy(doctorReport = report, statusBanner = "Diagnostics refreshed.") }
    }
}
