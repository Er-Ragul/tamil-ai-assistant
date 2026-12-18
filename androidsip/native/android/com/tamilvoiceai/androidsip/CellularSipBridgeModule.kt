package com.tamilvoiceai.androidsip

import android.Manifest
import android.app.role.RoleManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.telecom.TelecomManager
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.WritableMap
import com.facebook.react.modules.core.DeviceEventManagerModule

/**
 * React Native NativeModule exposing Cellular SIM call handling, Android permissions,
 * WebRTC/WebSocket AI audio bridge, and RFC 3261 SIP Trunk controls to vanilla JS.
 */
class CellularSipBridgeModule(
    private val reactContext: ReactApplicationContext
) : ReactContextBaseJavaModule(reactContext) {

    companion object {
        const val NAME = "CellularSipBridge"
        private const val REQ_PERMISSIONS = 4101
        private const val REQ_DIALER_ROLE = 4102
    }

    init {
        CellularBridgeCoordinator.eventEmitter = { eventName, params ->
            sendEventToJs(eventName, params)
        }
    }

    override fun getName(): String = NAME

    private fun requiredPermissions(): Array<String> {
        val list = mutableListOf(
            Manifest.permission.READ_PHONE_STATE,
            Manifest.permission.READ_CALL_LOG,
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.CALL_PHONE
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            list.add(Manifest.permission.ANSWER_PHONE_CALLS)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            list.add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            list.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        return list.toTypedArray()
    }

    @ReactMethod
    fun getPermissionStatus(promise: Promise) {
        try {
            val map = Arguments.createMap()
            var allGranted = true
            for (perm in requiredPermissions()) {
                val granted = ContextCompat.checkSelfPermission(reactContext, perm) == PackageManager.PERMISSION_GRANTED
                map.putBoolean(perm.substringAfterLast('.'), granted)
                if (!granted) allGranted = false
            }
            map.putBoolean("allGranted", allGranted)
            map.putBoolean("handleCallsAllowed", CellularBridgeCoordinator.handleCallsAllowed)
            promise.resolve(map)
        } catch (e: Exception) {
            promise.reject("PERM_CHECK_ERR", e.message, e)
        }
    }

    @ReactMethod
    fun requestCallPermissions(promise: Promise) {
        try {
            val activity = reactContext.currentActivity
            if (activity == null) {
                promise.reject("NO_ACTIVITY", "Current Activity is unavailable")
                return
            }
            ActivityCompat.requestPermissions(activity, requiredPermissions(), REQ_PERMISSIONS)
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("PERM_REQ_ERR", e.message, e)
        }
    }

    @ReactMethod
    fun requestDialerRole(promise: Promise) {
        try {
            val activity = reactContext.currentActivity
            if (activity == null) {
                promise.reject("NO_ACTIVITY", "Current Activity is unavailable")
                return
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val roleManager = reactContext.getSystemService(Context.ROLE_SERVICE) as RoleManager
                if (roleManager.isRoleAvailable(RoleManager.ROLE_DIALER) && !roleManager.isRoleHeld(RoleManager.ROLE_DIALER)) {
                    val intent = roleManager.createRequestRoleIntent(RoleManager.ROLE_DIALER)
                    activity.startActivityForResult(intent, REQ_DIALER_ROLE)
                }
            } else {
                val intent = Intent(TelecomManager.ACTION_CHANGE_DEFAULT_DIALER).apply {
                    putExtra(TelecomManager.EXTRA_CHANGE_DEFAULT_DIALER_PACKAGE_NAME, reactContext.packageName)
                }
                activity.startActivityForResult(intent, REQ_DIALER_ROLE)
            }
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("DIALER_ROLE_ERR", e.message, e)
        }
    }

    @ReactMethod
    fun setHandleCallsAllowed(allowed: Boolean, promise: Promise) {
        CellularBridgeCoordinator.handleCallsAllowed = allowed
        promise.resolve(allowed)
    }

    @ReactMethod
    fun configureBackend(
        backendUrl: String,
        useSpeakerphoneBridge: Boolean,
        autoAnswerDelayMs: Int,
        promise: Promise
    ) {
        CellularBridgeCoordinator.backendUrl = backendUrl.trim().trimEnd('/')
        CellularBridgeCoordinator.useSpeakerphoneBridge = useSpeakerphoneBridge
        CellularBridgeCoordinator.autoAnswerDelayMs = autoAnswerDelayMs.toLong()
        promise.resolve(true)
    }

    @ReactMethod
    fun setBluetoothHfpBridge(enabled: Boolean, promise: Promise) {
        CellularBridgeCoordinator.useBluetoothHfpBridge = enabled
        promise.resolve(enabled)
    }

    @ReactMethod
    fun checkBackendCellularStatus(backendUrl: String, promise: Promise) {
        Thread {
            try {
                val probe = AiWebRtcConnector({}, {}, { _, _ -> }, {}, {})
                val json = probe.fetchCellularStatus(backendUrl)
                promise.resolve(json.toString())
            } catch (e: Exception) {
                promise.reject("BACKEND_STATUS_ERR", e.message, e)
            }
        }.start()
    }

    @ReactMethod
    fun connectAiBridge(callerLabel: String, promise: Promise) {
        try {
            CellularBridgeCoordinator.startAiBridge(reactContext, callerLabel.ifBlank { "Manual Test" })
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("BRIDGE_CONNECT_ERR", e.message, e)
        }
    }

    @ReactMethod
    fun disconnectAiBridge(promise: Promise) {
        CellularBridgeCoordinator.stopAiBridge("js_disconnect")
        promise.resolve(true)
    }

    @ReactMethod
    fun answerIncomingCall(promise: Promise) {
        promise.resolve(CellularBridgeCoordinator.answerIncomingCall(reactContext))
    }

    @ReactMethod
    fun hangupCall(promise: Promise) {
        promise.resolve(CellularBridgeCoordinator.hangupCall(reactContext))
    }

    @ReactMethod
    fun sendTextToAi(text: String, promise: Promise) {
        CellularBridgeCoordinator.sendTextToAi(text)
        promise.resolve(true)
    }

    @ReactMethod
    fun startSipTrunk(port: Int, promise: Promise) {
        try {
            val endpoint = CellularBridgeCoordinator.startSipTrunk(port)
            promise.resolve(endpoint)
        } catch (e: Exception) {
            promise.reject("SIP_START_ERR", e.message, e)
        }
    }

    @ReactMethod
    fun stopSipTrunk(promise: Promise) {
        CellularBridgeCoordinator.stopSipTrunk()
        promise.resolve(true)
    }

    @ReactMethod
    fun getBridgeStatus(promise: Promise) {
        val map = Arguments.createMap().apply {
            putString("callState", CellularBridgeCoordinator.currentCallState)
            putString("callerNumber", CellularBridgeCoordinator.currentCallerNumber)
            putBoolean("handleCallsAllowed", CellularBridgeCoordinator.handleCallsAllowed)
            putBoolean("bridgeConnected", CellularBridgeCoordinator.isBridgeConnected())
            putBoolean("sipTrunkRunning", CellularBridgeCoordinator.isSipTrunkRunning())
            putString("backendUrl", CellularBridgeCoordinator.backendUrl)
        }
        promise.resolve(map)
    }

    // Required stubs for React Native NativeEventEmitter
    @ReactMethod
    fun addListener(eventName: String) = Unit

    @ReactMethod
    fun removeListeners(count: Int) = Unit

    private fun sendEventToJs(eventName: String, params: Map<String, Any?>) {
        if (!reactContext.hasActiveReactInstance()) return
        val map: WritableMap = Arguments.createMap()
        for ((k, v) in params) {
            when (v) {
                null -> map.putNull(k)
                is Boolean -> map.putBoolean(k, v)
                is Int -> map.putInt(k, v)
                is Double -> map.putDouble(k, v)
                is Float -> map.putDouble(k, v.toDouble())
                else -> map.putString(k, v.toString())
            }
        }
        reactContext
            .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
            .emit(eventName, map)
    }
}
