plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.appleocr.mobile"
    compileSdk = 35

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // Official ONNX Runtime Mobile / Android package (supports CPU, XNNPACK, and NNAPI)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("org.json:json:20240303")
}
