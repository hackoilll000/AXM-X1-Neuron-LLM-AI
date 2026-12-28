package com.example.engine

import android.app.ActivityManager
import android.content.Context
import android.os.Build

data class DoctorReport(
    val cpuCores: Int,
    val primaryAbi: String,
    val supportedAbis: String,
    val simdCapability: String,
    val totalRamMb: Long,
    val availRamMb: Long,
    val recommendedCtx: Int,
    val recommendedThreads: Int,
    val androidVersion: String,
    val hasInternetPermission: Boolean,
    val axmcHostStatus: String,
    val runtimeEngine: String,
) {
    fun toJson(): String = buildString {
        appendLine("{")
        appendLine("  \"runtime_engine\": \"$runtimeEngine\",")
        appendLine("  \"cpu_cores\": $cpuCores,")
        appendLine("  \"primary_abi\": \"$primaryAbi\",")
        appendLine("  \"supported_abis\": \"$supportedAbis\",")
        appendLine("  \"simd\": \"$simdCapability\",")
        appendLine("  \"ram_total_mb\": $totalRamMb,")
        appendLine("  \"ram_available_mb\": $availRamMb,")
        appendLine("  \"recommended_ctx\": $recommendedCtx,")
        appendLine("  \"recommended_threads\": $recommendedThreads,")
        appendLine("  \"android_sdk\": \"$androidVersion\",")
        appendLine("  \"internet_permission_declared\": $hasInternetPermission,")
        appendLine("  \"air_gapped_offline\": ${!hasInternetPermission},")
        appendLine("  \"axmc_native_toolchain\": \"$axmcHostStatus\"")
        append("}")
    }
}

object HardwareDoctor {
    fun inspect(context: Context): DoctorReport {
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val abis = Build.SUPPORTED_ABIS ?: arrayOf("unknown")
        val primary = abis.firstOrNull() ?: "unknown"
        val simd = when {
            primary.contains("arm64") -> "ARM64 NEON / ASIMD"
            primary.contains("x86_64") -> "x86-64 SSE4.2 / AVX2"
            else -> "Scalar Portable"
        }

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val totalMb = if (mi.totalMem > 0) mi.totalMem / (1024L * 1024L)
            else Runtime.getRuntime().maxMemory() / (1024L * 1024L)
        val availMb = if (mi.availMem > 0) mi.availMem / (1024L * 1024L)
            else (Runtime.getRuntime().maxMemory() - (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory())) / (1024L * 1024L)

        val recommendedCtx = when {
            availMb >= 2048 -> 2048
            availMb >= 1024 -> 1024
            availMb >= 512 -> 512
            else -> 256
        }
        val recommendedThreads = (cores - 1).coerceIn(1, 6)

        val pm = context.packageManager
        val hasNet = runCatching {
            val pi = pm.getPackageInfo(context.packageName, android.content.pm.PackageManager.GET_PERMISSIONS)
            pi.requestedPermissions?.contains(android.Manifest.permission.INTERNET) == true
        }.getOrDefault(false)

        return DoctorReport(
            cpuCores = cores,
            primaryAbi = primary,
            supportedAbis = abis.joinToString(", "),
            simdCapability = simd,
            totalRamMb = totalMb,
            availRamMb = availMb,
            recommendedCtx = recommendedCtx,
            recommendedThreads = recommendedThreads,
            androidVersion = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
            hasInternetPermission = hasNet,
            axmcHostStatus = "Host CLI build required (axmc + NDK unavailable in container)",
            runtimeEngine = "AXM-X1: Neuron Pure Offline Engine v1.0.0",
        )
    }
}
