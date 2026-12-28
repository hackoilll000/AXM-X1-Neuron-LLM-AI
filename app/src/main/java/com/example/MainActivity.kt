package com.example

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChatBubble
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.HealthAndSafety
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.HealthAndSafety
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.ui.AxmStudioViewModel
import com.example.ui.StudioTab
import com.example.ui.screens.ChatScreen
import com.example.ui.screens.DoctorScreen
import com.example.ui.screens.ModelsScreen
import com.example.ui.screens.TrainScreen
import com.example.ui.theme.AxmAiTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            AxmAiTheme {
                AxmStudioApp()
            }
        }
    }
}

@Composable
private fun AxmStudioApp(vm: AxmStudioViewModel = viewModel()) {
    val state by vm.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var pendingExportFormat by remember { mutableStateOf("AXMQ") }

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri != null) {
            var name: String? = null
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) name = cursor.getString(0)
            }
            vm.importFromSaf(uri, name)
        }
    }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/octet-stream"),
    ) { uri: Uri? ->
        if (uri != null) vm.exportActiveModelToSaf(uri, pendingExportFormat)
    }

    val navItems = listOf(
        Triple(StudioTab.CHAT, Icons.Filled.ChatBubble, Icons.Outlined.ChatBubbleOutline),
        Triple(StudioTab.TRAIN, Icons.Filled.ModelTraining, Icons.Outlined.ModelTraining),
        Triple(StudioTab.MODELS, Icons.Filled.Layers, Icons.Outlined.Layers),
        Triple(StudioTab.DOCTOR, Icons.Filled.HealthAndSafety, Icons.Outlined.HealthAndSafety),
    )

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .windowInsetsPadding(WindowInsets.safeDrawing),
    ) {
        val isWide = maxWidth >= 680.dp

        val mainContent: @Composable () -> Unit = {
            Column(modifier = Modifier.fillMaxSize()) {
                // Top Header Bar
                Surface(
                    color = MaterialTheme.colorScheme.background,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 10.dp),
                    ) {
                        Column {
                            Text(
                                text = "AXM-X1: Neuron",
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.onBackground,
                            )
                            Text(
                                text = state.loadedModel?.let { "${it.config.name} · ${it.config.quantType.label}" } ?: "Initializing engine…",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                        Surface(
                            color = MaterialTheme.colorScheme.secondaryContainer,
                            shape = RoundedCornerShape(999.dp),
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp),
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Lock,
                                    contentDescription = "Offline air-gapped mode",
                                    tint = MaterialTheme.colorScheme.secondary,
                                    modifier = Modifier.size(12.dp),
                                )
                                Text(
                                    text = "AIR-GAPPED",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.secondary,
                                )
                            }
                        }
                    }
                }

                // Status / Error Banners
                AnimatedVisibility(visible = state.errorBanner != null || state.statusBanner != null) {
                    val isErr = state.errorBanner != null
                    val text = state.errorBanner ?: state.statusBanner.orEmpty()
                    Surface(
                        color = if (isErr) MaterialTheme.colorScheme.errorContainer else MaterialTheme.colorScheme.primaryContainer,
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 4.dp),
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier.padding(start = 12.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
                        ) {
                            Text(
                                text = text,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (isErr) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
                                modifier = Modifier.weight(1f),
                            )
                            IconButton(onClick = { vm.dismissBanners() }) {
                                Icon(
                                    imageVector = Icons.Filled.Close,
                                    contentDescription = "Dismiss notification",
                                    tint = if (isErr) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(16.dp),
                                )
                            }
                        }
                    }
                }

                // Content Body
                Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                    if (state.isBootstrapping && state.loadedModel == null) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier.align(Alignment.Center).padding(24.dp),
                        ) {
                            CircularProgressIndicator(color = MaterialTheme.colorScheme.primary)
                            Text("Training starter mini-LLM offline…", style = MaterialTheme.typography.titleMedium)
                            Text(
                                text = "Step ${state.trainLogs.lastOrNull()?.step ?: 0}/60 · loss ${state.trainLogs.lastOrNull()?.let { "%.3f".format(it.loss) } ?: "…"}",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.secondary,
                            )
                        }
                    } else {
                        when (state.activeTab) {
                            StudioTab.CHAT -> ChatScreen(
                                state = state,
                                onPromptChange = vm::updatePrompt,
                                onSend = vm::sendMessage,
                                onStop = vm::stopGeneration,
                                onClear = vm::clearChat,
                                onToggleSamplerSheet = vm::setSamplerSheetVisible,
                                onUpdateSampler = vm::updateSampler,
                                onUpdateMaxTokens = vm::updateMaxTokens,
                                onUpdateTemplate = vm::updateTemplate,
                                onUpdateSystemPrompt = vm::updateSystemPrompt,
                            )
                            StudioTab.TRAIN -> TrainScreen(
                                state = state,
                                onSelectSteps = vm::updateTrainSteps,
                                onSelectDim = vm::updateTrainDim,
                                onSelectLayers = vm::updateTrainLayers,
                                onSelectQuant = vm::updateTrainQuant,
                                onStartTraining = vm::startTraining,
                                onCancelTraining = vm::cancelTraining,
                            )
                            StudioTab.MODELS -> ModelsScreen(
                                state = state,
                                onToggleJson = vm::toggleInspectJson,
                                onConvert = vm::convertActiveModel,
                                onImportSaf = { importLauncher.launch(arrayOf("*/*")) },
                                onExportSaf = { fmt ->
                                    pendingExportFormat = fmt
                                    val ext = if (fmt.equals("GGUF", true)) "gguf" else "axmq"
                                    val base = state.loadedModel?.config?.name ?: "axm-model"
                                    exportLauncher.launch("$base.$ext")
                                },
                                onLoadSaved = vm::loadSavedModel,
                                onDeleteSaved = vm::deleteSavedModel,
                            )
                            StudioTab.DOCTOR -> DoctorScreen(
                                state = state,
                                onRefresh = vm::refreshDoctor,
                            )
                        }
                    }
                }
            }
        }

        if (isWide) {
            Row(modifier = Modifier.fillMaxSize()) {
                NavigationRail(
                    containerColor = MaterialTheme.colorScheme.surface,
                    modifier = Modifier.fillMaxHeight(),
                ) {
                    Spacer(Modifier.size(16.dp))
                    navItems.forEach { (tab, filled, outlined) ->
                        val selected = state.activeTab == tab
                        NavigationRailItem(
                            selected = selected,
                            onClick = { vm.selectTab(tab) },
                            icon = { Icon(if (selected) filled else outlined, contentDescription = tab.label) },
                            label = { Text(tab.label, style = MaterialTheme.typography.labelSmall) },
                            colors = NavigationRailItemDefaults.colors(
                                selectedIconColor = MaterialTheme.colorScheme.primary,
                                selectedTextColor = MaterialTheme.colorScheme.primary,
                                indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                            ),
                            modifier = Modifier.testTag("nav_${tab.name.lowercase()}"),
                        )
                    }
                }
                Box(modifier = Modifier.weight(1f).fillMaxHeight()) { mainContent() }
            }
        } else {
            Scaffold(
                containerColor = MaterialTheme.colorScheme.background,
                contentWindowInsets = WindowInsets(0, 0, 0, 0),
                bottomBar = {
                    NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
                        navItems.forEach { (tab, filled, outlined) ->
                            val selected = state.activeTab == tab
                            NavigationBarItem(
                                selected = selected,
                                onClick = { vm.selectTab(tab) },
                                icon = { Icon(if (selected) filled else outlined, contentDescription = tab.label) },
                                label = { Text(tab.label, style = MaterialTheme.typography.labelSmall) },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = MaterialTheme.colorScheme.primary,
                                    selectedTextColor = MaterialTheme.colorScheme.primary,
                                    indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                                ),
                                modifier = Modifier.testTag("nav_${tab.name.lowercase()}"),
                            )
                        }
                    }
                },
            ) { innerPadding ->
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(innerPadding),
                ) {
                    mainContent()
                }
            }
        }
    }
}
