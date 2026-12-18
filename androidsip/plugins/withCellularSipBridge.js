/**
 * Expo Config Plugin (Vanilla JavaScript) for `androidsip`.
 *
 * When running `npx expo prebuild --platform android`, this plugin automatically:
 * 1. Adds all required Android Telephony, Microphone, Foreground Service, and Network permissions.
 * 2. Registers `CellularCallService` (InCallService) & `IncomingCallReceiver` (PHONE_STATE) in AndroidManifest.xml.
 * 3. Enables cleartext LAN traffic so local `http://192.168.x.x:8000` Tamil Voice AI servers connect cleanly.
 * 4. Copies custom Kotlin native modules (`native/android/com/tamilvoiceai/androidsip/*.kt`) into the prebuilt Android project.
 * 5. Adds OkHttp3 dependency to `android/app/build.gradle`.
 * 6. Registers `CellularSipBridgePackage()` inside `MainApplication.kt`.
 */

const fs = require("fs");
const path = require("path");
const {
  withAndroidManifest,
  withAppBuildGradle,
  withDangerousMod,
  withMainApplication,
} = require("expo/config-plugins");

const ANDROID_PERMISSIONS = [
  "android.permission.INTERNET",
  "android.permission.ACCESS_NETWORK_STATE",
  "android.permission.WAKE_LOCK",
  "android.permission.RECORD_AUDIO",
  "android.permission.MODIFY_AUDIO_SETTINGS",
  "android.permission.READ_PHONE_STATE",
  "android.permission.ANSWER_PHONE_CALLS",
  "android.permission.READ_CALL_LOG",
  "android.permission.CALL_PHONE",
  "android.permission.FOREGROUND_SERVICE",
  "android.permission.FOREGROUND_SERVICE_MICROPHONE",
  "android.permission.FOREGROUND_SERVICE_PHONE_CALL",
  "android.permission.POST_NOTIFICATIONS",
  "android.permission.BLUETOOTH",
  "android.permission.BLUETOOTH_CONNECT",
];

function ensureUsesPermission(manifest, permName) {
  if (!manifest["uses-permission"]) {
    manifest["uses-permission"] = [];
  }
  const exists = manifest["uses-permission"].some(
    (entry) => entry.$ && entry.$["android:name"] === permName
  );
  if (!exists) {
    manifest["uses-permission"].push({
      $: { "android:name": permName },
    });
  }
}

function withCellularManifest(config) {
  return withAndroidManifest(config, (mod) => {
    const manifest = mod.modResults.manifest;

    ANDROID_PERMISSIONS.forEach((perm) => ensureUsesPermission(manifest, perm));

    const app = manifest.application && manifest.application[0];
    if (!app) {
      return mod;
    }

    // Allow direct LAN HTTP (e.g. http://192.168.1.7:8000) in addition to HTTPS
    app.$["android:usesCleartextTraffic"] = "true";

    if (!app.service) {
      app.service = [];
    }
    const serviceName = "com.tamilvoiceai.androidsip.CellularCallService";
    const hasService = app.service.some(
      (s) => s.$ && s.$["android:name"] === serviceName
    );
    if (!hasService) {
      app.service.push({
        $: {
          "android:name": serviceName,
          "android:permission": "android.permission.BIND_INCALL_SERVICE",
          "android:exported": "true",
          "android:foregroundServiceType": "phoneCall|microphone",
        },
        "meta-data": [
          {
            $: {
              "android:name": "android.telecom.IN_CALL_SERVICE_UI",
              "android:value": "true",
            },
          },
          {
            $: {
              "android:name": "android.telecom.IN_CALL_SERVICE_RINGING",
              "android:value": "true",
            },
          },
        ],
        "intent-filter": [
          {
            action: [
              {
                $: { "android:name": "android.telecom.InCallService" },
              },
            ],
          },
        ],
      });
    }

    if (!app.receiver) {
      app.receiver = [];
    }
    const receiverName = "com.tamilvoiceai.androidsip.IncomingCallReceiver";
    const hasReceiver = app.receiver.some(
      (r) => r.$ && r.$["android:name"] === receiverName
    );
    if (!hasReceiver) {
      app.receiver.push({
        $: {
          "android:name": receiverName,
          "android:exported": "true",
        },
        "intent-filter": [
          {
            action: [
              {
                $: { "android:name": "android.intent.action.PHONE_STATE" },
              },
            ],
          },
        ],
      });
    }

    return mod;
  });
}

function withCellularKotlinSources(config) {
  return withDangerousMod(config, [
    "android",
    async (mod) => {
      const projectRoot = mod.modRequest.projectRoot;
      const srcDir = path.join(
        projectRoot,
        "native",
        "android",
        "com",
        "tamilvoiceai",
        "androidsip"
      );
      const dstDir = path.join(
        mod.modRequest.platformProjectRoot,
        "app",
        "src",
        "main",
        "java",
        "com",
        "tamilvoiceai",
        "androidsip"
      );

      if (fs.existsSync(srcDir)) {
        fs.mkdirSync(dstDir, { recursive: true });
        const files = fs.readdirSync(srcDir);
        for (const file of files) {
          if (file.endsWith(".kt") || file.endsWith(".java")) {
            fs.copyFileSync(path.join(srcDir, file), path.join(dstDir, file));
          }
        }
      }
      return mod;
    },
  ]);
}

function withOkHttpDependency(config) {
  return withAppBuildGradle(config, (mod) => {
    const depLine = '    implementation("com.squareup.okhttp3:okhttp:4.12.0")';
    if (!mod.modResults.contents.includes("com.squareup.okhttp3:okhttp")) {
      mod.modResults.contents = mod.modResults.contents.replace(
        /dependencies\s*\{/,
        `dependencies {\n${depLine}`
      );
    }
    return mod;
  });
}

function withMainApplicationPackage(config) {
  return withMainApplication(config, (mod) => {
    let contents = mod.modResults.contents;
    const pkgImport = "import com.tamilvoiceai.androidsip.CellularSipBridgePackage";
    if (!contents.includes(pkgImport)) {
      contents = contents.replace(
        /package\s+[^\n]+\n/,
        (match) => `${match}${pkgImport}\n`
      );
    }
    if (!contents.includes("CellularSipBridgePackage()")) {
      if (contents.includes("PackageList(this).packages.apply {")) {
        contents = contents.replace(
          "PackageList(this).packages.apply {",
          "PackageList(this).packages.apply {\n              add(CellularSipBridgePackage())"
        );
      } else if (contents.includes("packages.add(")) {
        contents = contents.replace(
          "return packages",
          "packages.add(CellularSipBridgePackage())\n      return packages"
        );
      }
    }
    mod.modResults.contents = contents;
    return mod;
  });
}

function withCellularSipBridge(config) {
  config = withCellularManifest(config);
  config = withCellularKotlinSources(config);
  config = withOkHttpDependency(config);
  config = withMainApplicationPackage(config);
  return config;
}

module.exports = withCellularSipBridge;
