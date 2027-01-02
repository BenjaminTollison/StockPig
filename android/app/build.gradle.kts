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

// Release signing is read from ~/.gradle/gradle.properties, never from the repository.
// Without it, assembleRelease makes an unsigned file.
val storePath = providers.gradleProperty("stockpigStoreFile").orNull

android {
    namespace = "io.github.benjamintollison.stockpig"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.benjamintollison.stockpig"
        minSdk = 24
        targetSdk = 36
        versionCode = 17
        versionName = "1.1.0"
    }
    signingConfigs {
        if (storePath != null) {
            create("release") {
                storeFile = file(storePath)
                storePassword = providers.gradleProperty("stockpigStorePassword").get()
                keyAlias = providers.gradleProperty("stockpigKeyAlias").get()
                keyPassword = providers.gradleProperty("stockpigKeyPassword").get()
            }
        }
    }
    buildTypes {
        release {
            isDebuggable = false
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    sourceSets.getByName("main").assets.directories.add(generated.get().asFile.path)
}

tasks.named("preBuild") { dependsOn(copyIn) }
