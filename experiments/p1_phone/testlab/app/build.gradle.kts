plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }
android {
    namespace = "dev.p1probe"
    compileSdk = 34
    defaultConfig {
        applicationId = "dev.p1probe"
        minSdk = 26
        targetSdk = 29   // keeps plain File writes to /sdcard/Download working (see plan, risk R3)
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    androidResources { noCompress += listOf("tflite", "bin", "json") }
    // payload/ (models, inputs, manifest) is made by prep_payload.py and shipped inside the TEST apk
    sourceSets.getByName("androidTest").assets.srcDir("../payload")
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}
dependencies {
    androidTestImplementation("org.tensorflow:tensorflow-lite:2.16.1")
    androidTestImplementation("androidx.test:runner:1.5.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
}
