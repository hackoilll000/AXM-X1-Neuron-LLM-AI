package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val AxmDarkColorScheme = darkColorScheme(
    primary = AxmCyan,
    onPrimary = AxmCyanOn,
    primaryContainer = AxmCyanContainer,
    onPrimaryContainer = AxmCyan,
    secondary = AxmEmerald,
    onSecondary = AxmEmeraldOn,
    secondaryContainer = AxmEmeraldContainer,
    onSecondaryContainer = AxmEmerald,
    tertiary = AxmAmber,
    onTertiary = AxmAmberOn,
    tertiaryContainer = AxmAmberContainer,
    onTertiaryContainer = AxmAmber,
    error = AxmCoral,
    onError = ObsidianVoid,
    errorContainer = AxmCoralContainer,
    onErrorContainer = AxmCoral,
    background = ObsidianVoid,
    onBackground = TextPrimary,
    surface = CarbonSurface,
    onSurface = TextPrimary,
    surfaceVariant = ConsoleElevated,
    onSurfaceVariant = TextSecondary,
    surfaceContainerLowest = ObsidianVoid,
    surfaceContainerLow = CarbonSurface,
    surfaceContainer = ConsoleElevated,
    surfaceContainerHigh = ConsoleHigh,
    outline = BorderSubtle,
    outlineVariant = ConsoleElevated,
)

val AxmShapes = Shapes(
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(14.dp),
    large = RoundedCornerShape(20.dp),
    extraLarge = RoundedCornerShape(24.dp),
)

@Composable
fun AxmAiTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = AxmDarkColorScheme,
        typography = AxmTypography,
        shapes = AxmShapes,
        content = content,
    )
}
