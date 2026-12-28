package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.SuggestionChipDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.example.R
import com.example.engine.ChatTemplate
import com.example.engine.InferenceTelemetry
import com.example.engine.SamplerConfig
import com.example.ui.ChatMessage
import com.example.ui.StudioUiState
import com.example.ui.formatParamCount

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    state: StudioUiState,
    onPromptChange: (String) -> Unit,
    onSend: (String?) -> Unit,
    onStop: () -> Unit,
    onClear: () -> Unit,
    onToggleSamplerSheet: (Boolean) -> Unit,
    onUpdateSampler: (SamplerConfig) -> Unit,
    onUpdateMaxTokens: (Int) -> Unit,
    onUpdateTemplate: (ChatTemplate) -> Unit,
    onUpdateSystemPrompt: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val listState = rememberLazyListState()
    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.content?.length) {
        if (state.messages.isNotEmpty()) {
            listState.animateScrollToItem(state.messages.lastIndex)
        }
    }

    Column(modifier = modifier.fillMaxSize()) {
        // Active telemetry strip
        state.lastTelemetry?.let { tel ->
            TelemetryStrip(tel)
        }

        // Messages or empty hero state
        if (state.messages.isEmpty()) {
            EmptyChatHero(
                state = state,
                onSelectPrompt = { prompt -> onSend(prompt) },
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
            )
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(state.messages, key = { it.id }) { msg ->
                    ChatBubble(msg = msg)
                }
            }
        }

        // Composer bar
        Surface(
            color = MaterialTheme.colorScheme.surface,
            tonalElevation = 4.dp,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8.dp, vertical = 8.dp),
            ) {
                IconButton(
                    onClick = { onToggleSamplerSheet(true) },
                    modifier = Modifier.testTag("sampler_settings_button"),
                ) {
                    Icon(
                        imageVector = Icons.Filled.Tune,
                        contentDescription = "Sampling and template settings",
                        tint = MaterialTheme.colorScheme.primary,
                    )
                }

                if (state.messages.isNotEmpty()) {
                    IconButton(
                        onClick = onClear,
                        modifier = Modifier.testTag("clear_chat_button"),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.DeleteSweep,
                            contentDescription = "Clear conversation",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }

                OutlinedTextField(
                    value = state.promptDraft,
                    onValueChange = onPromptChange,
                    placeholder = {
                        Text(
                            text = "Ask offline or /stats, /reset",
                            style = MaterialTheme.typography.bodyMedium,
                        )
                    },
                    singleLine = false,
                    maxLines = 3,
                    shape = RoundedCornerShape(16.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = MaterialTheme.colorScheme.primary,
                        unfocusedBorderColor = MaterialTheme.colorScheme.outline,
                        focusedContainerColor = MaterialTheme.colorScheme.surfaceContainer,
                        unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainer,
                    ),
                    textStyle = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier
                        .weight(1f)
                        .testTag("chat_prompt_input"),
                )

                Spacer(Modifier.width(6.dp))

                val canSend = state.promptDraft.isNotBlank() && state.loadedModel != null
                Surface(
                    onClick = { if (state.isGenerating) onStop() else onSend(null) },
                    enabled = state.isGenerating || canSend,
                    shape = CircleShape,
                    color = if (state.isGenerating) MaterialTheme.colorScheme.errorContainer
                    else if (canSend) MaterialTheme.colorScheme.primary
                    else MaterialTheme.colorScheme.surfaceContainerHigh,
                    modifier = Modifier
                        .size(48.dp)
                        .testTag(if (state.isGenerating) "stop_button" else "send_button"),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = if (state.isGenerating) Icons.Filled.Stop else Icons.AutoMirrored.Filled.Send,
                            contentDescription = if (state.isGenerating) "Stop generation" else "Send prompt offline",
                            tint = if (state.isGenerating) MaterialTheme.colorScheme.error
                            else if (canSend) MaterialTheme.colorScheme.onPrimary
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
            }
        }
    }

    if (state.showSamplerSheet) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet(
            onDismissRequest = { onToggleSamplerSheet(false) },
            sheetState = sheetState,
            containerColor = MaterialTheme.colorScheme.surface,
        ) {
            SamplerSheetContent(
                sampler = state.samplerConfig,
                maxTokens = state.maxTokens,
                template = state.chatTemplate,
                systemPrompt = state.systemPrompt,
                onUpdateSampler = onUpdateSampler,
                onUpdateMaxTokens = onUpdateMaxTokens,
                onUpdateTemplate = onUpdateTemplate,
                onUpdateSystemPrompt = onUpdateSystemPrompt,
                onClose = { onToggleSamplerSheet(false) },
            )
        }
    }
}

@Composable
private fun TelemetryStrip(tel: InferenceTelemetry) {
    Surface(
        color = MaterialTheme.colorScheme.surfaceContainer,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 6.dp),
        shape = RoundedCornerShape(10.dp),
    ) {
        Row(
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
        ) {
            MetricPill("TTFT", "${"%.1f".format(tel.ttftMs)}ms", MaterialTheme.colorScheme.primary)
            MetricPill("PREFILL", "${"%.0f".format(tel.prefillTokPerSec)}t/s", MaterialTheme.colorScheme.secondary)
            MetricPill("DECODE", "${"%.1f".format(tel.decodeTokPerSec)}t/s", MaterialTheme.colorScheme.secondary)
            MetricPill("HEAP", "${"%.1f".format(tel.peakHeapMb)}MB", MaterialTheme.colorScheme.tertiary)
        }
    }
}

@Composable
private fun MetricPill(label: String, value: String, color: Color) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.labelLarge, color = color)
    }
}

@Composable
private fun EmptyChatHero(
    state: StudioUiState,
    onSelectPrompt: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val previewPainter = if (LocalInspectionMode.current) painterResource(R.drawable.img_axm_hero_banner) else null
    LazyColumn(
        modifier = modifier,
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        item {
            Surface(
                shape = RoundedCornerShape(20.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
                color = MaterialTheme.colorScheme.surface,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Box(modifier = Modifier.fillMaxWidth()) {
                    AsyncImage(
                        model = R.drawable.img_axm_hero_banner,
                        contentDescription = "AXM-X1: Neuron architecture banner",
                        placeholder = previewPainter,
                        error = previewPainter,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .fillMaxWidth()
                            .aspectRatio(16f / 9f),
                    )
                    Box(
                        modifier = Modifier
                            .matchParentSize()
                            .background(
                                Brush.horizontalGradient(
                                    colors = listOf(
                                        MaterialTheme.colorScheme.background.copy(alpha = 0.94f),
                                        MaterialTheme.colorScheme.background.copy(alpha = 0.65f),
                                        Color.Transparent,
                                    ),
                                ),
                            ),
                    )
                    Column(
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier
                            .align(Alignment.BottomStart)
                            .padding(18.dp),
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Lock,
                                contentDescription = "Air-gapped privacy",
                                tint = MaterialTheme.colorScheme.secondary,
                                modifier = Modifier.size(14.dp),
                            )
                            Text(
                                text = "SECRET<STR> ISOLATED · 0 NETWORK",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.secondary,
                            )
                        }
                        Text(
                            text = "AXM-X1: Neuron Studio",
                            style = MaterialTheme.typography.headlineMedium,
                            color = MaterialTheme.colorScheme.onBackground,
                        )
                        val m = state.loadedModel
                        Text(
                            text = if (m != null) {
                                "${m.config.name} · ${formatParamCount(m.totalParameters)} params · ${m.config.nLayers}L · ${m.config.quantType.label}"
                            } else {
                                "Loading neural weights…"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        item {
            Text(
                text = "QUICK OFFLINE PROMPTS",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))
            val suggestions = listOf(
                "Hi",
                "Kaise ho?",
                "Why is the sky blue?",
                "Write a short story about a curious robot",
                "Write a Python function to check if a number is prime",
                "What is (15 + 27) * 2?",
            )
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                suggestions.forEach { prompt ->
                    SuggestionChip(
                        onClick = { onSelectPrompt(prompt) },
                        label = {
                            Text(
                                text = prompt,
                                style = MaterialTheme.typography.bodyMedium,
                                modifier = Modifier.padding(vertical = 4.dp),
                            )
                        },
                        icon = {
                            Icon(
                                imageVector = if (prompt.startsWith("/")) Icons.Filled.Memory else Icons.Filled.AutoAwesome,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(16.dp),
                            )
                        },
                        colors = SuggestionChipDefaults.suggestionChipColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainer,
                            labelColor = MaterialTheme.colorScheme.onSurface,
                        ),
                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
        }

        item {
            Surface(
                color = MaterialTheme.colorScheme.surfaceContainer,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = "FROM-SCRATCH NEURAL TRANSFORMER",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        text = "Every response is generated token-by-token by our own Pre-RMSNorm + GQA + RoPE + SwiGLU Transformer weights trained from scratch with zero templates or external weights.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun ChatBubble(msg: ChatMessage) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (msg.isUser) Arrangement.End else Arrangement.Start,
    ) {
        Surface(
            color = if (msg.isUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainer,
            border = BorderStroke(
                1.dp,
                if (msg.isUser) MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                else MaterialTheme.colorScheme.outlineVariant,
            ),
            shape = RoundedCornerShape(
                topStart = 16.dp,
                topEnd = 16.dp,
                bottomStart = if (msg.isUser) 16.dp else 4.dp,
                bottomEnd = if (msg.isUser) 4.dp else 16.dp,
            ),
            modifier = Modifier.widthIn(max = 310.dp),
        ) {
            Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = if (msg.isUser) "YOU · SECRET<STR>" else "AXM-X1 · OFFLINE",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (msg.isUser) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary,
                        fontWeight = FontWeight.Bold,
                    )
                    if (msg.isStreaming) {
                        Text(
                            text = "● STREAMING",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.tertiary,
                        )
                    }
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = msg.content.ifEmpty { if (msg.isStreaming) "…" else "" },
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                msg.telemetry?.takeIf { !msg.isUser }?.let { t ->
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "${t.generatedTokens} tok · ${"%.1f".format(t.decodeTokPerSec)} tok/s · TTFT ${"%.1f".format(t.ttftMs)}ms · ${t.quantLabel}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun SamplerSheetContent(
    sampler: SamplerConfig,
    maxTokens: Int,
    template: ChatTemplate,
    systemPrompt: String,
    onUpdateSampler: (SamplerConfig) -> Unit,
    onUpdateMaxTokens: (Int) -> Unit,
    onUpdateTemplate: (ChatTemplate) -> Unit,
    onUpdateSystemPrompt: (String) -> Unit,
    onClose: () -> Unit,
) {
    Column(
        verticalArrangement = Arrangement.spacedBy(12.dp),
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp)
            .padding(bottom = 28.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Inference & Sampler", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) { Text("Done") }
        }

        Text("CHAT TEMPLATE", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.horizontalScroll(rememberScrollState()),
        ) {
            ChatTemplate.entries.forEach { tpl ->
                FilterChip(
                    selected = template == tpl,
                    onClick = { onUpdateTemplate(tpl) },
                    label = { Text(tpl.label, style = MaterialTheme.typography.labelMedium) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                        selectedLabelColor = MaterialTheme.colorScheme.primary,
                    ),
                )
            }
        }

        SliderRow("Temperature", "${"%.2f".format(sampler.temperature)}", sampler.temperature, 0f..1.5f) {
            onUpdateSampler(sampler.copy(temperature = it))
        }
        SliderRow("Top-K", "${sampler.topK}", sampler.topK.toFloat(), 1f..80f) {
            onUpdateSampler(sampler.copy(topK = it.toInt()))
        }
        SliderRow("Top-P (Nucleus)", "${"%.2f".format(sampler.topP)}", sampler.topP, 0.1f..1.0f) {
            onUpdateSampler(sampler.copy(topP = it))
        }
        SliderRow("Min-P", "${"%.2f".format(sampler.minP)}", sampler.minP, 0f..0.3f) {
            onUpdateSampler(sampler.copy(minP = it))
        }
        SliderRow("Repetition Penalty", "${"%.2f".format(sampler.repetitionPenalty)}", sampler.repetitionPenalty, 1.0f..1.5f) {
            onUpdateSampler(sampler.copy(repetitionPenalty = it))
        }
        SliderRow("Max New Tokens", "$maxTokens", maxTokens.toFloat(), 16f..128f) {
            onUpdateMaxTokens(it.toInt())
        }

        OutlinedTextField(
            value = systemPrompt,
            onValueChange = onUpdateSystemPrompt,
            label = { Text("System Prompt (Secret<String>)") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun SliderRow(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit,
) {
    Column {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(valueText, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
        }
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = MaterialTheme.colorScheme.primary,
                activeTrackColor = MaterialTheme.colorScheme.primary,
            ),
        )
    }
}
