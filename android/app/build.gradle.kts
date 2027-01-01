plugins {
    id("com.android.application")
}

// The calculations are built once, in blood/. The pack holds the seasons so far, already added up.
// It isn't in git; make it from the desktop's downloads with
//     node android/make_pack.mjs
val generated = layout.buildDirectory.dir("generated/stockpig")
val copyIn = tasks.register<Sync>("copyPlannerAndPack") {
    from(rootDir.parentFile.resolve("blood/stockpig.wasm"))
    from(rootDir.resolve("pack")) { into("pack") }
    into(generated)
    val index = rootDir.resolve("pack/index.json")
    doFirst { require(index.exists()) { "Make the pack first: node android/make_pack.mjs" } }
}

android {
    namespace = "io.github.benjamintollison.stockpig"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.benjamintollison.stockpig"
        minSdk = 24
        targetSdk = 36
        versionCode = 10
        versionName = "0.10.0"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    sourceSets.getByName("main").assets.directories.add(generated.get().asFile.path)
}

tasks.named("preBuild") { dependsOn(copyIn) }
