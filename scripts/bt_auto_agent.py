#!/usr/bin/env python3
"""Headless BlueZ auto-accept Bluetooth pairing & HFP authorization agent for TamilVoiceAI-BT.

Registers a `NoInputNoOutput` `org.bluez.Agent1` default agent on the system D-Bus so
Android phones (e.g., vivo Y75, Redmi, Nothing) can pair and connect HFP calls to
`TamilVoiceAI-BT` without a desktop GUI confirmation dialog rejecting the request.
"""

from __future__ import annotations

import logging
import signal
import sys

import dbus
import dbus.mainloop.glib
import dbus.service
from gi.repository import GLib

AGENT_INTERFACE = "org.bluez.Agent1"
AGENT_PATH = "/com/tamilvoiceai/bt_agent"
BUS_NAME = "org.bluez"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] bt_auto_agent: %(message)s",
)
logger = logging.getLogger("bt_auto_agent")


def _trust_device(bus: dbus.SystemBus, device_path: str) -> None:
    try:
        props = dbus.Interface(
            bus.get_object(BUS_NAME, device_path),
            "org.freedesktop.DBus.Properties",
        )
        props.Set("org.bluez.Device1", "Trusted", dbus.Boolean(True))
        logger.info("Marked device %s as Trusted=True", device_path)
    except Exception as exc:
        logger.warning("Could not set Trusted=True on %s: %s", device_path, exc)


class AutoAcceptAgent(dbus.service.Object):
    """Auto-accepts SSP pairing, passkey confirmation, PIN requests, and HFP service authorization."""

    def __init__(self, bus: dbus.SystemBus, path: str) -> None:
        super().__init__(bus, path)
        self._bus = bus

    @dbus.service.method(AGENT_INTERFACE, in_signature="", out_signature="")
    def Release(self) -> None:  # noqa: N802
        logger.info("Agent released by bluetoothd")

    @dbus.service.method(AGENT_INTERFACE, in_signature="os", out_signature="")
    def AuthorizeService(self, device: str, uuid: str) -> None:  # noqa: N802
        logger.info("AuthorizeService accepted: device=%s uuid=%s", device, uuid)
        _trust_device(self._bus, device)

    @dbus.service.method(AGENT_INTERFACE, in_signature="o", out_signature="s")
    def RequestPinCode(self, device: str) -> str:  # noqa: N802
        logger.info("RequestPinCode -> '0000' for %s", device)
        _trust_device(self._bus, device)
        return "0000"

    @dbus.service.method(AGENT_INTERFACE, in_signature="o", out_signature="u")
    def RequestPasskey(self, device: str) -> dbus.UInt32:  # noqa: N802
        logger.info("RequestPasskey -> 0 for %s", device)
        _trust_device(self._bus, device)
        return dbus.UInt32(0)

    @dbus.service.method(AGENT_INTERFACE, in_signature="ouq", out_signature="")
    def DisplayPasskey(self, device: str, passkey: int, entered: int) -> None:  # noqa: N802
        logger.info("DisplayPasskey: device=%s passkey=%06u entered=%u", device, passkey, entered)

    @dbus.service.method(AGENT_INTERFACE, in_signature="os", out_signature="")
    def DisplayPinCode(self, device: str, pincode: str) -> None:  # noqa: N802
        logger.info("DisplayPinCode: device=%s pin=%s", device, pincode)

    @dbus.service.method(AGENT_INTERFACE, in_signature="ou", out_signature="")
    def RequestConfirmation(self, device: str, passkey: int) -> None:  # noqa: N802
        logger.info("RequestConfirmation AUTO-ACCEPTED: device=%s passkey=%06u", device, passkey)
        _trust_device(self._bus, device)

    @dbus.service.method(AGENT_INTERFACE, in_signature="o", out_signature="")
    def RequestAuthorization(self, device: str) -> None:  # noqa: N802
        logger.info("RequestAuthorization AUTO-ACCEPTED: device=%s", device)
        _trust_device(self._bus, device)

    @dbus.service.method(AGENT_INTERFACE, in_signature="", out_signature="")
    def Cancel(self) -> None:  # noqa: N802
        logger.info("Pairing request cancelled by remote device")


def _configure_adapter(bus: dbus.SystemBus, alias: str = "TamilVoiceAI-BT") -> None:
    mgr = dbus.Interface(bus.get_object(BUS_NAME, "/"), "org.freedesktop.DBus.ObjectManager")
    for path, ifaces in mgr.GetManagedObjects().items():
        if "org.bluez.Adapter1" in ifaces:
            props = dbus.Interface(bus.get_object(BUS_NAME, path), "org.freedesktop.DBus.Properties")
            props.Set("org.bluez.Adapter1", "Powered", dbus.Boolean(True))
            if alias:
                props.Set("org.bluez.Adapter1", "Alias", dbus.String(alias))
            props.Set("org.bluez.Adapter1", "PairableTimeout", dbus.UInt32(0))
            props.Set("org.bluez.Adapter1", "Pairable", dbus.Boolean(True))
            props.Set("org.bluez.Adapter1", "DiscoverableTimeout", dbus.UInt32(0))
            props.Set("org.bluez.Adapter1", "Discoverable", dbus.Boolean(True))
            logger.info("Configured adapter %s (Alias=%s, Pairable=True, Discoverable=True, Timeout=0)", path, alias)


def main() -> int:
    dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    _configure_adapter(bus)

    agent = AutoAcceptAgent(bus, AGENT_PATH)
    agent_mgr = dbus.Interface(bus.get_object(BUS_NAME, "/org/bluez"), "org.bluez.AgentManager1")
    agent_mgr.RegisterAgent(AGENT_PATH, "NoInputNoOutput")
    agent_mgr.RequestDefaultAgent(AGENT_PATH)
    logger.info("Registered default NoInputNoOutput BlueZ agent at %s — ready for incoming phone pairing!", AGENT_PATH)

    loop = GLib.MainLoop()

    def _shutdown(*_args: object) -> None:
        logger.info("Shutting down bt_auto_agent...")
        try:
            agent_mgr.UnregisterAgent(AGENT_PATH)
        except Exception:
            pass
        loop.quit()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    _ = agent
    loop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
