/**
 * Expo configuration for Android SIP / Cellular SIM -> Tamil Voice AI Gateway.
 * Uses Expo Prebuild (`npx expo prebuild --platform android`) with custom Kotlin modules.
 */

module.exports = {
  expo: {
    name: "Tamil Voice AI SIP",
    slug: "androidsip",
    version: "1.0.0",
    orientation: "portrait",
    icon: "./assets/icon.png",
    userInterfaceStyle: "dark",
    android: {
      package: "com.tamilvoiceai.androidsip",
      adaptiveIcon: {
        backgroundColor: "#0F172A",
        foregroundImage: "./assets/android-icon-foreground.png",
        backgroundImage: "./assets/android-icon-background.png",
        monochromeImage: "./assets/android-icon-monochrome.png",
      },
      permissions: [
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
      ],
    },
    web: {
      favicon: "./assets/favicon.png",
    },
    plugins: ["./plugins/withCellularSipBridge"],
  },
};
