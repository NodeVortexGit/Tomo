plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "dev.tomo.phone"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.tomo.phone"
        minSdk = 28 // Android 9: ImageDecoder, for the pictures sent from the phone
        targetSdk = 35
        versionCode = 1
        versionName = "0.2.0"
    }

    signingConfigs {
        // The app's own key, so a new version installs over the old one: a keystore kept out
        // of the repo (on GitHub it comes from the repo's secrets, see build.yml).
        System.getenv("ANDROID_KEYSTORE_FILE")?.takeIf { it.isNotEmpty() }?.let { path ->
            create("tomo") {
                storeFile = file(path)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                keyAlias = "tomo"
                keyPassword = storePassword
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // Without the app's own key, the debug key: the APK still installs, but not over a release.
            signingConfig = signingConfigs.findByName("tomo") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
    }
    testOptions {
        // EchoTomoTest talks to a stand-in Tomo (tests/echo_tomo.py) at this address, when it's given.
        unitTests.all { test -> System.getenv("TOMO_ECHO")?.let { test.environment("TOMO_ECHO", it) } }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0") // the internet link's WebSocket
    implementation("com.google.android.gms:play-services-code-scanner:16.1.0") // the link's QR code, scanned
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303") // Android's org.json, for the JVM tests
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
}
