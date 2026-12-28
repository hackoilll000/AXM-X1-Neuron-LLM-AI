package com.example.engine

/**
 * Zero-Trust Privacy taint wrapper mirroring AXM-LANG's compile-time `Secret<T>` (AXM-SEC-201).
 *
 * User prompts and local chat history are wrapped inside `Secret<String>`. Its `toString()`
 * always redacts contents so sensitive prompts cannot accidentally flow into logs, analytics,
 * or outbound channels; only explicit air-gapped local compute scopes may unwrap it.
 */
class Secret<T> private constructor(private val value: T) {

    /**
     * Explicit boundary for offline on-device inference/tokenization only.
     * Enforces auditability alongside AndroidManifest having zero INTERNET permission.
     */
    fun <R> withLocalOfflineScope(block: (T) -> R): R = block(value)

    override fun toString(): String = "[REDACTED:Secret<T>]"

    override fun equals(other: Any?): Boolean = false

    override fun hashCode(): Int = System.identityHashCode(this)

    companion object {
        fun <T> wrap(value: T): Secret<T> = Secret(value)
    }
}
