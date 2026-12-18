package com.tamilvoiceai.androidsip

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.telephony.TelephonyManager
import android.util.Log

/**
 * Listens for incoming cellular SIM PHONE_STATE broadcasts so the app can detect
 * and answer incoming calls via TelecomManager even when not set as the system Default Dialer.
 *
 * Strictly obeys `CellularBridgeCoordinator.handleCallsAllowed` (the UI permission toggle).
 */
class IncomingCallReceiver : BroadcastReceiver() {
    companion object {
        private const val TAG = "IncomingCallReceiver"
    }

    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action != TelephonyManager.ACTION_PHONE_STATE_CHANGED) return
        val state = intent.getStringExtra(TelephonyManager.EXTRA_STATE) ?: return
        @Suppress("DEPRECATION")
        val incomingNumber = intent.getStringExtra(TelephonyManager.EXTRA_INCOMING_NUMBER) ?: "SIM Caller"

        Log.i(TAG, "PHONE_STATE changed -> $state (caller=$incomingNumber)")
        when (state) {
            TelephonyManager.EXTRA_STATE_RINGING -> {
                CellularBridgeCoordinator.onIncomingCellularRing(context.applicationContext, incomingNumber, null)
            }
            TelephonyManager.EXTRA_STATE_OFFHOOK -> {
                if (CellularBridgeCoordinator.handleCallsAllowed && !CellularBridgeCoordinator.isBridgeConnected()) {
                    CellularBridgeCoordinator.onCellularCallAnswered(context.applicationContext, incomingNumber)
                }
            }
            TelephonyManager.EXTRA_STATE_IDLE -> {
                if (CellularBridgeCoordinator.currentCallState != "IDLE") {
                    CellularBridgeCoordinator.onCellularCallEnded()
                }
            }
        }
    }
}
