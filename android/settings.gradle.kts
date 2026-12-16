// Tomo on the phone: the Android app that reaches Tomo on the computer
// through its internet link (tomo/remote.py there).
//
// Maven Central is asked through Google's copy of it first: Central itself
// turns away shared build machines that ask too often (HTTP 429 — GitHub's
// among them), and then the build fails before it starts.
pluginManagement {
    repositories {
        google()
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        mavenCentral()
    }
}

rootProject.name = "TomoPhone"
include(":app")
