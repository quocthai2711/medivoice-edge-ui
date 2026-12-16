// MediVoice Edge for Android tablets (offline). The UI is the same web app as the laptop
// (web/dist-android, copied into the APK's assets at build time); a small local server written
// in Kotlin answers its /api/* calls with on-device ASR (sherpa-onnx), MT (llama.cpp, HY-MT1.5)
// and TTS (sherpa-onnx). Học (learn) and Sức khỏe (health) run the laptop's own Python modules
// in an embedded CPython (Chaquopy), with the tablet's microphone, ASR and TTS underneath.
// Models are not in the APK: see README.md (adb push to the app folder).
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

val llamaDir: String = (project.findProperty("llamaDir") as String?)
    ?: "D:/QBao projects/_tools/android/src/llama.cpp-b13171"

android {
    namespace = "vn.medivoice.edge"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "vn.medivoice.edge"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DLLAMA_DIR=$llamaDir", "-DANDROID_STL=c++_shared", "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON", "-DCMAKE_BUILD_TYPE=Release")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        getByName("debug") {
            // Native code is always built optimised: a debug llama.cpp is 10x slower.
            externalNativeBuild { cmake { arguments += "-DCMAKE_BUILD_TYPE=Release" } }
        }
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    packaging {
        jniLibs { useLegacyPackaging = false }  // stored uncompressed, 16 KB aligned
    }
    androidResources { noCompress += listOf("onnx", "gguf", "bin") }
}

dependencies {
    implementation("org.nanohttpd:nanohttpd:2.3.1")
}

// The web UI: the laptop app's front end built for the tablet (cd web; pnpm build:android ->
// web/dist-android), served by the in-app server. A separate folder, so building for the
// tablet never swaps the files under a running laptop app (web/dist).
// Sync, not Copy: hashed bundles that a newer web build dropped must leave the APK too.
val webDist = rootProject.file("../web/dist-android")
val copyWeb by tasks.registering(Sync::class) {
    doFirst {
        if (!webDist.resolve("index.html").isFile) {
            throw GradleException("Chưa build giao diện cho tablet: cd web; pnpm build:android")
        }
    }
    from(webDist)
    into(layout.projectDirectory.dir("src/main/assets/web"))
}
tasks.named("preBuild") { dependsOn(copyWeb) }

// --- Python: the laptop's Học + Sức khỏe back end, unchanged -------------------------------
// The files are taken from the repo at every build (src/web/learn_*.py, health_adapter.py,
// src/health/, the audio helpers), so the tablet runs exactly the laptop's code. Android-only
// glue lives in src/main/python (mv_bridge.py, stub fastapi / sounddevice / package inits).
val repo = rootProject.file("..")
val laptopPy = layout.buildDirectory.dir("generated/laptop-python")
val copyLaptopPython by tasks.registering(Sync::class) {
    from(repo.resolve("src/web")) {
        // Học, Sức khỏe, phiếu tóm tắt (clinical_routes), Nạp WAV (batch), Đoạn dài (longform_routes)
        include("learn_*.py", "health_adapter.py", "clinical_routes.py", "batch.py", "longform_routes.py")
        into("src/web")
    }
    from(repo.resolve("src/health")) {
        include("*.py")
        exclude("eval_ocr.py", "fetch_real.py")  // laptop command-line tools
        into("src/health")
    }
    from(repo.resolve("src/clinical")) { include("*.py"); into("src/clinical") }
    from(repo.resolve("src/pipeline")) {
        include("audio_frontend.py", "safety_guard.py", "asr_engine.py", "generation_guard.py")
        into("src/pipeline")
    }
    from(repo.resolve("src/pipeline/longform")) { include("*.py"); into("src/pipeline/longform") }
    // long-form: transcript clean-up, end-of-speech (Silero needs onnxruntime: EnergyVAD here,
    // the laptop's own fallback) and sentence completeness
    from(repo.resolve("src/pipeline/asr")) { include("postprocess.py", "endpoint.py", "completeness.py"); into("src/pipeline/asr") }
    // the drug lexicon: visit summary (medicines section) and long-form transcript corrections
    from(repo.resolve("src/pipeline/medical_terms")) { include("*.py"); into("src/pipeline/medical_terms") }
    from(repo.resolve("src/desktop")) { include("audio_capture.py", "state.py", "translation_audio.py"); into("src/desktop") }
    into(laptopPy)
}
// The curriculum (data/phrasebook/*.json): copied into the app's files folder at start-up,
// where the learn module reads it like on the laptop.
val pyData = layout.buildDirectory.dir("generated/py-assets")
val copyPyData by tasks.registering(Sync::class) {
    from(repo.resolve("data/phrasebook")) { include("*.json"); into("pydata/phrasebook") }
    from(repo.resolve("configs")) { include("emergency_terms.json", "medical_terms/*.json"); into("pydata/configs") }
    // Đoạn dài's text boundary models + fitted combiners (without them every pause ended a sentence)
    from(repo.resolve("src/pipeline/longform/data")) { into("pydata/longform") }
    into(pyData)
}
android.sourceSets.getByName("main").assets.srcDir(pyData)
tasks.named("preBuild") { dependsOn(copyLaptopPython, copyPyData) }
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("PythonSources") }.configureEach {
    dependsOn(copyLaptopPython)
}

chaquopy {
    defaultConfig {
        version = "3.10"
        buildPython((project.findProperty("buildPython") as String?)
            ?: "D:/QBao projects/_tools/uv-python/cpython-3.10-windows-x86_64-none/python.exe")
        pip {
            options("--timeout", "180")  // chaquo.com can be slow from here
            options("--retries", "10")
            install("numpy==1.26.2")
            install("opencv-python==4.5.1.48")  // src/health/bp_ocr.py (reading a BP monitor photo)
        }
    }
    sourceSets {
        getByName("main") {
            srcDir("src/main/python")
            srcDir(laptopPy)
        }
    }
}
