plugins {
    id("java")
}

group = "de.lorenz"
version = "1.0-SNAPSHOT"

repositories {
    mavenCentral()
}

java {
    toolchain {
        languageVersion = JavaLanguageVersion.of(25)
    }
}


dependencies {
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    compileOnly("org.projectlombok:lombok:1.18.48")
    annotationProcessor("org.projectlombok:lombok:1.18.48")

    testCompileOnly("org.projectlombok:lombok:1.18.48")
    testAnnotationProcessor("org.projectlombok:lombok:1.18.48")
    implementation("org.knowm.xchart:xchart:3.8.8")
    implementation("com.google.code.gson:gson:2.11.0")

    implementation("io.github.beehive-lab:tornado-runtime:8.3.0-jdk22plus")
    implementation("io.github.beehive-lab:tornado-drivers-metal:8.3.0-jdk22plus")
}

// Optionen für TornadoVM: Zugriff auf native Bibliotheken (Metal-Treiber) und Backend wählen
val tornadoJvmArgs = listOf("--enable-native-access=ALL-UNNAMED", "-Dtornado.enabled.backends=metal")

tasks.test {
    useJUnitPlatform()
    jvmArgs(tornadoJvmArgs)
}

// gilt für alle main()-Starts über Gradle, auch wenn IntelliJ sie über Gradle ausführt
tasks.withType<JavaExec>().configureEach {
    jvmArgs(tornadoJvmArgs)
}