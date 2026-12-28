/*
 * AXM-AI v1.0.0 — Thin Android JNI Bridge for libaxm_ai.so (ARM64-v8a)
 * Compiles alongside C11 emitted by: axmc src/main.axm --emit c11 -o build/axm_ai.c
 */
#include <jni.h>
#include <stdint.h>
#include <string.h>

extern int32_t axm_engine_load(const char *path);
extern int32_t axm_engine_generate(const char *prompt, int32_t max_tokens, float temp, char *out_buf, int32_t out_cap);
extern void    axm_engine_free(void);

JNIEXPORT jint JNICALL
Java_com_example_engine_AxmNativeBridge_loadModel(JNIEnv *env, jobject thiz, jstring jpath) {
    (void)thiz;
    const char *path = (*env)->GetStringUTFChars(env, jpath, NULL);
    if (!path) return -1;
    int32_t rc = axm_engine_load(path);
    (*env)->ReleaseStringUTFChars(env, jpath, path);
    return rc;
}

JNIEXPORT jstring JNICALL
Java_com_example_engine_AxmNativeBridge_generate(
    JNIEnv *env, jobject thiz, jstring jprompt, jint max_tokens, jfloat temp) {
    (void)thiz;
    const char *prompt = (*env)->GetStringUTFChars(env, jprompt, NULL);
    if (!prompt) return (*env)->NewStringUTF(env, "");
    char buf[4096];
    memset(buf, 0, sizeof(buf));
    axm_engine_generate(prompt, (int32_t)max_tokens, (float)temp, buf, (int32_t)sizeof(buf) - 1);
    (*env)->ReleaseStringUTFChars(env, jprompt, prompt);
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT void JNICALL
Java_com_example_engine_AxmNativeBridge_release(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    axm_engine_free();
}
