// Top-level build file where you can add configuration options common to all sub-projects/modules.
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.compose) apply false
    // 2026-10-02新增（設計文件§5）：根專案只登記版本，實際套用在 app 模組
    alias(libs.plugins.secrets) apply false
}