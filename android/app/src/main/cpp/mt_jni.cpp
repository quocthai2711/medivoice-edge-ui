// JNI bridge: HY-MT1.5-1.8B (GGUF) through llama.cpp, greedy decoding — the same settings as
// the laptop (src/pipeline/pairs/mt.py: temperature 0, top_k 1, repeat penalty 1.05, max 256
// tokens, a truncated answer is refused). The prompt arrives already rendered with the model's
// chat template (Kotlin side), so it is tokenized with special tokens and no extra BOS.
#include <jni.h>
#include <android/log.h>

#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "mvmt"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

struct Engine {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    int n_threads = 4;
    int n_ctx = 1024;
    std::mutex mu;
};

Engine g;

std::string jstr(JNIEnv *env, jstring s) {
    if (!s) return {};
    const char *c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

std::string piece(llama_token t) {
    char buf[256];
    int n = llama_token_to_piece(g.vocab, t, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big(-n, '\0');
        llama_token_to_piece(g.vocab, t, big.data(), (int) big.size(), 0, true);
        return big;
    }
    return std::string(buf, n);
}

// Java strings are modified UTF-8; build the result from bytes to keep CJK / Vietnamese intact.
jstring to_java(JNIEnv *env, const std::string &s) {
    jbyteArray bytes = env->NewByteArray((jsize) s.size());
    env->SetByteArrayRegion(bytes, 0, (jsize) s.size(), (const jbyte *) s.data());
    jclass strCls = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(strCls, "<init>", "([BLjava/lang/String;)V");
    jstring enc = env->NewStringUTF("UTF-8");
    auto out = (jstring) env->NewObject(strCls, ctor, bytes, enc);
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(enc);
    return out;
}

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_vn_medivoice_edge_Mt_nativeLoad(JNIEnv *env, jobject, jstring path, jint threads, jint nctx) {
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.ctx) return JNI_TRUE;
    llama_backend_init();
    auto mp = llama_model_default_params();
    std::string p = jstr(env, path);
    g.model = llama_model_load_from_file(p.c_str(), mp);
    if (!g.model) {
        LOGE("cannot load %s", p.c_str());
        return JNI_FALSE;
    }
    g.n_threads = threads > 0 ? threads : 4;
    g.n_ctx = nctx > 0 ? nctx : 1024;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) g.n_ctx;
    cp.n_batch = 512;
    cp.n_threads = g.n_threads;
    cp.n_threads_batch = g.n_threads;
    g.ctx = llama_init_from_model(g.model, cp);
    if (!g.ctx) {
        llama_model_free(g.model);
        g.model = nullptr;
        LOGE("cannot create context");
        return JNI_FALSE;
    }
    g.vocab = llama_model_get_vocab(g.model);
    LOGI("loaded %s (threads %d, ctx %d)", p.c_str(), g.n_threads, g.n_ctx);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_medivoice_edge_Mt_nativeGenerate(JNIEnv *env, jobject, jstring jprompt, jint maxTokens) {
    std::lock_guard<std::mutex> lock(g.mu);
    if (!g.ctx) return nullptr;
    std::string prompt = jstr(env, jprompt);

    // Tokenize (special tokens parsed, no BOS added: the template carries it).
    int n = -llama_tokenize(g.vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, false, true);
    std::vector<llama_token> toks(n);
    if (llama_tokenize(g.vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), n, false, true) < 0) {
        LOGE("tokenize failed");
        return nullptr;
    }
    if ((int) toks.size() + maxTokens + 8 > g.n_ctx) {
        LOGE("prompt too long: %zu tokens", toks.size());
        return nullptr;
    }

    llama_memory_clear(llama_get_memory(g.ctx), true);

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler *smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g.vocab), 64, 1.05f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::string out;
    bool finished = false;
    if (llama_decode(g.ctx, llama_batch_get_one(toks.data(), (int32_t) toks.size())) != 0) {
        llama_sampler_free(smpl);
        LOGE("prompt decode failed");
        return nullptr;
    }
    for (int i = 0; i < maxTokens; i++) {
        llama_token t = llama_sampler_sample(smpl, g.ctx, -1);
        if (llama_vocab_is_eog(g.vocab, t)) {
            finished = true;
            break;
        }
        out += piece(t);
        if (llama_decode(g.ctx, llama_batch_get_one(&t, 1)) != 0) {
            LOGE("decode failed at token %d", i);
            break;
        }
    }
    llama_sampler_free(smpl);
    if (!finished) {
        // Never serve a truncated clinical sentence (same rule as the laptop).
        LOGE("output hit max tokens (%d)", maxTokens);
        return nullptr;
    }
    return to_java(env, out);
}

extern "C" JNIEXPORT void JNICALL
Java_vn_medivoice_edge_Mt_nativeFree(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.ctx = nullptr;
    g.model = nullptr;
    g.vocab = nullptr;
}
