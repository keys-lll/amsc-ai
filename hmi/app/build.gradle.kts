plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    // 2026-10-02新增（設計文件§5）：編譯時把 MAPS_API_KEY 注入 Manifest 的 ${MAPS_API_KEY}
    alias(libs.plugins.secrets)
}

// 2026-10-02新增（設計文件§5）：金鑰只放 gitignored 的 local.properties；
// 沒有金鑰的人退回 local.defaults.properties 的 MISSING_KEY，仍可編譯（地圖灰屏但不崩）
secrets {
    propertiesFileName = "local.properties"
    defaultPropertiesFileName = "local.defaults.properties"
}

android {
    namespace = "com.example.driverhmi"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.example.driverhmi"
        minSdk = 26
        // 2026-10-05修正（兩版比較整合②）：簡章規定 Target SDK 34；compileSdk 維持 36.1 是因為 Compose／Maps 的 AAR 要求
        targetSdk = 34
        versionCode = System.getenv("ANDROID_VERSION_CODE")?.toIntOrNull() ?: 1
        versionName = System.getenv("ANDROID_VERSION_NAME") ?: "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        getByName("debug") {
            val ksPath = System.getenv("ANDROID_KEYSTORE_PATH")
            if (!ksPath.isNullOrBlank() && file(ksPath).exists()) {
                storeFile = file(ksPath)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("ANDROID_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            optimization {
                enable = false
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
        // 2026-10-03新增（導航）：secrets plugin 把 local.properties 的值（BRAIN2_BASE_URL）寫成
        // BuildConfig 欄位，ApiClient 才讀得到；AGP 8+ 預設不產生 BuildConfig，必須明確打開
        buildConfig = true
    }
}

dependencies {
    implementation("androidx.camera:camera-camera2:1.4.2")
    implementation("androidx.camera:camera-lifecycle:1.4.2")
    implementation("androidx.camera:camera-core:1.4.2")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation("com.squareup.retrofit2:retrofit:2.11.0")
    implementation("com.squareup.retrofit2:converter-gson:2.11.0")
    // 2026-10-02新增：設定 connect/read 逾時用（Retrofit 本來就依賴它，這裡明確宣告版本）
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    // 2026-10-02新增（設計文件§5）：Google Maps（Compose 包裝 + 底層 SDK），版本由 libs.versions.toml 統一管理
    implementation(libs.maps.compose)
    implementation(libs.play.services.maps)
    // 免金鑰 OpenStreetMap 原生圖磚地圖（不依賴 Google Maps API Key）
    implementation("org.osmdroid:osmdroid-android:6.1.20")
    testImplementation(libs.junit)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    debugImplementation(libs.androidx.compose.ui.tooling)
}