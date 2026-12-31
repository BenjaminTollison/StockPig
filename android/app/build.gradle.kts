plugins {
    id("com.android.application")
}

// The planner is built once, in blood/. The starter data file is optional: without it the app
// opens empty and waits for its first download. Make one with
//     uv run python phone_data.py android/starter/week.json
val generated = layout.buildDirectory.dir("generated/stockpig")
val copyIn = tasks.register<Sync>("copyPlannerAndStarter") {
    from(rootDir.parentFile.resolve("blood/stockpig.wasm"))
    from(rootDir.resolve("starter")) { include("week.json") }
    into(generated)
}

android {
    namespace = "io.github.benjamintollison.stockpig"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.benjamintollison.stockpig"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        // Where new data files come from. Empty until publishing them has been approved:
        // the app then never uses the network. Set it with -PstockpigDataUrl=https://...
        val url = providers.gradleProperty("stockpigDataUrl").getOrElse("")
        require(url.isEmpty() || url.startsWith("https://")) { "stockpigDataUrl must be an https address" }
        buildConfigField("String", "DATA_URL", "\"$url\"")
    }
    buildFeatures {
        buildConfig = true
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    sourceSets.getByName("main").assets.directories.add(generated.get().asFile.path)
}

tasks.named("preBuild") { dependsOn(copyIn) }
