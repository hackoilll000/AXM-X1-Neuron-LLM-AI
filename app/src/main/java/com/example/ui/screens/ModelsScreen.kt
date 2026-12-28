package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material.icons.filled.Verified
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.data.StoredModelInfo
import com.example.engine.AxmModel
import com.example.engine.DType
import com.example.ui.StudioUiState

@Composable
fun ModelsScreen(
    state: StudioUiState,
    onToggleJson: () -> Unit,
    onConvert: (String, DType) -> Unit,
    onImportSaf: () -> Unit,
    onExportSaf: (String) -> Unit,
    onLoadSaved: (StoredModelInfo) -> Unit,
    onDeleteSaved: (StoredModelInfo) -> Unit,
    modifier: Modifier = Modifier,
) {
    var targetFormat by remember { mutableStateOf("GGUF") }
    var targetQuant by remember { mutableStateOf(DType.Q8_0) }

    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Models & Codec", style = MaterialTheme.typography.headlineMedium)
                Text(
                    text = "Only real from-scratch trained neural Transformer checkpoints (.axmq / .gguf v3) — zero templates, zero cloud.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // SAF Import/Export row (zero storage permissions!)
        item {
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                OutlinedButton(
                    onClick = onImportSaf,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("import_model_button"),
                ) {
                    Icon(Icons.Filled.FileOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Import", style = MaterialTheme.typography.labelLarge)
                }
                OutlinedButton(
                    onClick = { onExportSaf("AXMQ") },
                    enabled = state.loadedModel != null,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("export_axmq_button"),
                ) {
                    Icon(Icons.Filled.SaveAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Save .axmq", style = MaterialTheme.typography.labelLarge)
                }
                OutlinedButton(
                    onClick = { onExportSaf("GGUF") },
                    enabled = state.loadedModel != null,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("export_gguf_button"),
                ) {
                    Icon(Icons.Filled.SaveAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Save .gguf", style = MaterialTheme.typography.labelLarge)
                }
            }
        }

        // Local Saved Neural Models (GGUF / AXMQ / AXMCKPT)
        item {
            Text(
                text = "TRAINED NEURAL MODELS (${state.savedModels.size})",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        items(state.savedModels, key = { it.path }) { info ->
            val isActive = state.activeModelFile == info.fileName
            val sizeLabel = if (info.sizeBytes >= 1024L * 1024L) {
                "${"%.2f".format(info.sizeBytes / (1024f * 1024f))} MB"
            } else {
                "${"%.1f".format(info.sizeBytes / 1024f)} KB"
            }
            Surface(
                color = if (isActive) MaterialTheme.colorScheme.surfaceContainerHigh else MaterialTheme.colorScheme.surface,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(
                    1.dp,
                    if (isActive) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.outlineVariant,
                ),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 14.dp, end = 4.dp, top = 8.dp, bottom = 8.dp),
                ) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Text(info.fileName, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurface)
                            if (isActive) {
                                Surface(
                                    color = MaterialTheme.colorScheme.secondaryContainer,
                                    shape = RoundedCornerShape(6.dp),
                                ) {
                                    Text(
                                        text = "ACTIVE",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.secondary,
                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                                    )
                                }
                            }
                        }
                        Text(
                            text = "${info.format} · $sizeLabel · sha256:${info.sha256Short}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    if (!isActive) {
                        TextButton(onClick = { onLoadSaved(info) }) {
                            Text("Load", color = MaterialTheme.colorScheme.primary)
                        }
                    }
                    IconButton(onClick = { onDeleteSaved(info) }) {
                        Icon(
                            Icons.Filled.DeleteOutline,
                            contentDescription = "Delete ${info.fileName}",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // Active Neural Weight Inspector
        state.loadedModel?.let { model ->
            item {
                InspectorCard(model = model, jsonMode = state.inspectJsonMode, onToggleJson = onToggleJson)
            }
        }

        // Bidirectional Converter + Parity Check
        item {
            Surface(
                color = MaterialTheme.colorScheme.surfaceContainer,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        Icon(Icons.Filled.SwapHoriz, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                        Text("BIDIRECTIONAL CONVERTER", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("AXMQ", "GGUF").forEach { fmt ->
                            FilterChip(
                                selected = targetFormat == fmt,
                                onClick = { targetFormat = fmt },
                                label = { Text("→ .$fmt", style = MaterialTheme.typography.labelMedium) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                    selectedLabelColor = MaterialTheme.colorScheme.primary,
                                ),
                            )
                        }
                    }

                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                    ) {
                        DType.entries.forEach { dt ->
                            FilterChip(
                                selected = targetQuant == dt,
                                onClick = { targetQuant = dt },
                                label = { Text(dt.label, style = MaterialTheme.typography.labelMedium) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = MaterialTheme.colorScheme.secondaryContainer,
                                    selectedLabelColor = MaterialTheme.colorScheme.secondary,
                                ),
                            )
                        }
                    }

                    Button(
                        onClick = { onConvert(targetFormat, targetQuant) },
                        enabled = state.loadedModel != null && !state.isConverting,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.primary,
                            contentColor = MaterialTheme.colorScheme.onPrimary,
                        ),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .testTag("convert_model_button"),
                    ) {
                        Text(
                            text = if (state.isConverting) "Converting & verifying..." else "Convert & Verify Parity",
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }
            }
        }

        // Round-trip Parity Report
        state.conversionSummary?.let { conv ->
            item {
                val p = conv.parity
                Surface(
                    color = if (p.passed) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.tertiaryContainer,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(
                            text = if (p.passed) "PARITY CHECK PASSED (${conv.targetQuant.label})" else "QUANTIZATION DRIFT SUMMARY (${conv.targetQuant.label})",
                            style = MaterialTheme.typography.labelMedium,
                            color = if (p.passed) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
                        )
                        Text(
                            text = "${conv.sourceLabel} → ${conv.targetLabel} | saved: ${conv.savedFileName}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Text(
                            text = "max_abs_diff = ${"%.6f".format(p.maxAbsDiff)} | mean = ${"%.6f".format(p.meanAbsDiff)} | min_cos = ${"%.5f".format(p.minCosineSim)}",
                            style = MaterialTheme.typography.labelSmall,
                        )
                        Text(
                            text = "size: ${conv.sourceBytes / 1024} KB weights → ${conv.targetBytes / 1024} KB file | worst: ${p.worstTensorName}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun InspectorCard(model: AxmModel, jsonMode: Boolean, onToggleJson: () -> Unit) {
    val c = model.config
    Surface(
        color = MaterialTheme.colorScheme.surface,
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Icon(Icons.Filled.Verified, contentDescription = null, tint = MaterialTheme.colorScheme.secondary, modifier = Modifier.size(18.dp))
                    Text("NEURAL CHECKPOINT", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
                }
                TextButton(onClick = onToggleJson) {
                    Icon(Icons.Filled.Code, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(if (jsonMode) "Table" else "JSON")
                }
            }

            if (jsonMode) {
                val json = buildString {
                    appendLine("{")
                    appendLine("  \"name\": \"${c.name}\",")
                    appendLine("  \"format\": \"${model.sourceFormat}\",")
                    appendLine("  \"architecture\": \"${c.architecture}\",")
                    appendLine("  \"quant\": \"${c.quantType.label}\",")
                    appendLine("  \"vocab_size\": ${c.vocabSize},")
                    appendLine("  \"dim\": ${c.dim}, \"hidden_dim\": ${c.hiddenDim},")
                    appendLine("  \"layers\": ${c.nLayers}, \"heads\": ${c.nHeads}, \"kv_heads\": ${c.nKvHeads},")
                    appendLine("  \"tensors\": ${model.tensors.size}, \"params\": ${model.totalParameters},")
                    appendLine("  \"weight_kb\": ${"%.1f".format(model.totalWeightBytes / 1024.0)},")
                    appendLine("  \"est_ram_mb\": ${"%.2f".format(model.estimatedRamMb())},")
                    appendLine("  \"sha256\": \"${model.sha256Hex.take(16)}...\"")
                    append("}")
                }
                Text(json, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
            } else {
                Text("${c.name} · ${model.sourceFormat}", style = MaterialTheme.typography.titleLarge)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    InspectStat("PARAMS", "${model.totalParameters}")
                    InspectStat("TENSORS", "${model.tensors.size}")
                    InspectStat("QUANT", c.quantType.label)
                    InspectStat("EST RAM", "${"%.1f".format(model.estimatedRamMb())}MB")
                }
                Text(
                    text = "dim=${c.dim} · hidden=${c.hiddenDim} · layers=${c.nLayers} · heads=${c.nHeads}/${c.nKvHeads} · vocab=${c.vocabSize} · θ=${c.ropeTheta.toInt()}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    text = "SHA-256: ${model.sha256Hex.take(24)}…",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.secondary,
                )
            }
        }
    }
}

@Composable
private fun InspectStat(label: String, value: String) {
    Column {
        Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurface)
    }
}
