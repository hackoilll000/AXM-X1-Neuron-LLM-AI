package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.engine.DType
import com.example.engine.TrainStepLog
import com.example.ui.StudioUiState

@Composable
fun TrainScreen(
    state: StudioUiState,
    onSelectSteps: (Int) -> Unit,
    onSelectDim: (Int) -> Unit,
    onSelectLayers: (Int) -> Unit,
    onSelectQuant: (DType) -> Unit,
    onStartTraining: () -> Unit,
    onCancelTraining: () -> Unit,
    modifier: Modifier = Modifier,
) {
    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "From-Scratch Trainer",
                    style = MaterialTheme.typography.headlineMedium,
                    color = MaterialTheme.colorScheme.onBackground,
                )
                Text(
                    text = "Analytical backpropagation + AdamW (β1=0.9, β2=0.95) + cosine LR + dual .axmq & .gguf v3 export.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // Loss Curve Card
        item {
            val logs = state.trainLogs
            val firstLoss = logs.firstOrNull()?.loss
            val lastLoss = logs.lastOrNull()?.loss
            Surface(
                color = MaterialTheme.colorScheme.surface,
                shape = RoundedCornerShape(18.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column {
                            Text("CROSS-ENTROPY LOSS", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            if (firstLoss != null && lastLoss != null) {
                                Text(
                                    text = "${"%.3f".format(firstLoss)} → ${"%.3f".format(lastLoss)}",
                                    style = MaterialTheme.typography.titleLarge,
                                    color = MaterialTheme.colorScheme.secondary,
                                )
                            } else {
                                Text("Ready to train", style = MaterialTheme.typography.titleLarge)
                            }
                        }
                        if (firstLoss != null && lastLoss != null && firstLoss > 0f) {
                            val dropPct = ((firstLoss - lastLoss) / firstLoss * 100f).coerceAtLeast(0f)
                            Surface(
                                color = MaterialTheme.colorScheme.secondaryContainer,
                                shape = RoundedCornerShape(8.dp),
                            ) {
                                Text(
                                    text = "-${"%.1f".format(dropPct)}%",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = MaterialTheme.colorScheme.secondary,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                )
                            }
                        }
                    }

                    LossChart(
                        logs = logs,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(170.dp),
                    )

                    if (state.isTraining) {
                        val last = logs.lastOrNull()
                        val progress = if (last != null) last.step.toFloat() / last.totalSteps else 0f
                        LinearProgressIndicator(
                            progress = { progress.coerceIn(0f, 1f) },
                            color = MaterialTheme.colorScheme.primary,
                            trackColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(6.dp),
                        )
                        Text(
                            text = "Step ${last?.step ?: 0}/${last?.totalSteps ?: state.trainSteps} · ${"%.0f".format(last?.tokensPerSec ?: 0f)} tok/s · ${state.trainElapsedMs}ms",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                }
            }
        }

        // Hyperparameter selectors
        item {
            Surface(
                color = MaterialTheme.colorScheme.surfaceContainer,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    ChipSelectorRow("STEPS", listOf(100, 200, 300, 500), state.trainSteps, { "$it" }, onSelectSteps)
                    ChipSelectorRow("EMBED DIM", listOf(32, 64, 96, 128), state.trainDim, { "d=$it" }, onSelectDim)
                    ChipSelectorRow("LAYERS", listOf(2, 3, 4), state.trainLayers, { "${it}L" }, onSelectLayers)
                    ChipSelectorRow("EXPORT QUANT", listOf(DType.F32, DType.Q8_0, DType.Q4_0), state.trainQuant, { it.label }, onSelectQuant)
                }
            }
        }

        // Primary action button
        item {
            if (state.isTraining) {
                OutlinedButton(
                    onClick = onCancelTraining,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .testTag("cancel_train_button"),
                ) {
                    Icon(Icons.Filled.Stop, contentDescription = null, tint = MaterialTheme.colorScheme.error)
                    Spacer(Modifier.width(8.dp))
                    Text("Stop Training", color = MaterialTheme.colorScheme.error)
                }
            } else {
                Button(
                    onClick = onStartTraining,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.primary,
                        contentColor = MaterialTheme.colorScheme.onPrimary,
                    ),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .testTag("start_train_button"),
                ) {
                    Icon(Icons.Filled.Bolt, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "Train & Export .axmq + .gguf",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }
        }

        // Last export badge
        state.lastExportFiles?.let { (axmq, gguf) ->
            item {
                Surface(
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier.padding(12.dp),
                    ) {
                        Icon(
                            Icons.Filled.CheckCircle,
                            contentDescription = "Exported",
                            tint = MaterialTheme.colorScheme.secondary,
                            modifier = Modifier.size(20.dp),
                        )
                        Column {
                            Text("DUAL EXPORT VERIFIED", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.secondary)
                            Text("$axmq  ·  $gguf", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurface)
                        }
                    }
                }
            }
        }

        // Corpus info
        item {
            Surface(
                color = MaterialTheme.colorScheme.surface,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        text = "CORPUS: assets/corpus_tech.txt (${"%.1f".format(state.corpusBytes / 1024f)} KB)",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        text = state.corpusPreview,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 5,
                    )
                }
            }
        }

        // Step log console
        if (state.trainLogs.isNotEmpty()) {
            item {
                Surface(
                    color = MaterialTheme.colorScheme.surfaceContainerLowest,
                    shape = RoundedCornerShape(14.dp),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("TRAINING LOG", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        state.trainLogs.takeLast(12).forEach { log ->
                            Text(
                                text = "step %3d/%d | loss=%.4f | lr=%.5f | %.0f tok/s | %dms"
                                    .format(log.step, log.totalSteps, log.loss, log.learningRate, log.tokensPerSec, log.elapsedMs),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.secondary,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun <T> ChipSelectorRow(
    label: String,
    options: List<T>,
    selected: T,
    format: (T) -> String,
    onSelect: (T) -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.horizontalScroll(rememberScrollState()),
        ) {
            options.forEach { opt ->
                FilterChip(
                    selected = opt == selected,
                    onClick = { onSelect(opt) },
                    label = { Text(format(opt), style = MaterialTheme.typography.labelMedium) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                        selectedLabelColor = MaterialTheme.colorScheme.primary,
                    ),
                )
            }
        }
    }
}

@Composable
private fun LossChart(logs: List<TrainStepLog>, modifier: Modifier = Modifier) {
    val lineColor = MaterialTheme.colorScheme.primary
    val fillStart = MaterialTheme.colorScheme.primary.copy(alpha = 0.28f)
    val fillEnd = MaterialTheme.colorScheme.primary.copy(alpha = 0.0f)
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val dotColor = MaterialTheme.colorScheme.secondary

    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        // Horizontal grid lines
        for (i in 0..3) {
            val y = h * (i / 3f)
            drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1.dp.toPx())
        }
        if (logs.size < 2) return@Canvas

        val maxLoss = logs.maxOf { it.loss }.coerceAtLeast(0.1f)
        val minLoss = logs.minOf { it.loss }.coerceAtMost(maxLoss - 0.05f)
        val span = (maxLoss - minLoss).coerceAtLeast(0.05f)

        val linePath = Path()
        val fillPath = Path()
        logs.forEachIndexed { idx, log ->
            val x = (idx.toFloat() / (logs.size - 1)) * w
            val norm = (log.loss - minLoss) / span
            val y = h - norm * (h - 14.dp.toPx()) - 7.dp.toPx()
            if (idx == 0) {
                linePath.moveTo(x, y)
                fillPath.moveTo(x, h)
                fillPath.lineTo(x, y)
            } else {
                linePath.lineTo(x, y)
                fillPath.lineTo(x, y)
            }
            if (idx == logs.lastIndex) {
                fillPath.lineTo(x, h)
                fillPath.close()
            }
        }
        drawPath(fillPath, Brush.verticalGradient(listOf(fillStart, fillEnd)))
        drawPath(
            linePath,
            color = lineColor,
            style = Stroke(width = 2.5.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round),
        )
        // Highlight final point
        val lastNorm = (logs.last().loss - minLoss) / span
        val lastY = h - lastNorm * (h - 14.dp.toPx()) - 7.dp.toPx()
        drawCircle(color = dotColor, radius = 4.5.dp.toPx(), center = Offset(w - 2.dp.toPx(), lastY))
    }
}
