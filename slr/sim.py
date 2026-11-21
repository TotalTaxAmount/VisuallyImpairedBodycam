
from __future__ import annotations

import asyncio
import logging

from slr.common.config import ControlsConfig, DeviceConfig, ServerConfig
from slr.device.main import DeviceApp
from slr.server.main import ServerApp

# A logger lets this file print timestamped messages via the standard logging system.
log = logging.getLogger(__name__)


async def run_sim(scfg: ServerConfig, dcfg: DeviceConfig, ccfg: ControlsConfig,
                  debug_view: bool | None = None, camera=None) -> None:
    # The device object is created later, but the callback below needs to reach it, so we
    # declare the variable first. ``DeviceApp | None`` means "a DeviceApp or nothing yet".
    device: DeviceApp | None = None

    def on_debug_key(key: str) -> None:
        """Called by the debug window (on its own thread) when a key is pressed.

        The device's keyboard handling lives on the asyncio event loop, so we cannot call it
        directly from another thread; ``call_soon_threadsafe`` queues the call safely.
        """
        if device is not None and device.loop is not None:
            device.loop.call_soon_threadsafe(device.inject_key, key)

    # Turn off network discovery: the device will be told the address directly.
    scfg.network.mdns = False  # everything is on localhost
    # Create and start the laptop-side server (detector, guidance, WebSocket + UDP listeners).
    server = ServerApp(scfg, debug_view=debug_view, on_debug_key=on_debug_key)
    await server.start()
    # The server may have been given port 0 ("pick any free port"), so ask it which ports it
    # actually got and point the device at them.
    ws, udp, http = server.ports
    dcfg.server.host = "127.0.0.1"
    dcfg.server.ws_port, dcfg.server.udp_port, dcfg.server.http_port = ws, udp, http
    # Create the simulated device: webcam, keyboard and speakers instead of Pi hardware.
    device = DeviceApp(dcfg, ccfg, sim=True, camera=camera)
    # Remember which event loop the device runs on, so on_debug_key can hand keys to it.
    device.loop = asyncio.get_running_loop()
    print("\nSLR SLR sim running. Put items on the list with `slr list add <item>` or at "
          f"http://127.0.0.1:{http}/  -  press q to quit.\n")
    # try/finally: whatever happens inside ``try`` (normal quit, error, Ctrl+C), the ``finally``
    # block always runs, so the server is always shut down cleanly.
    try:
        # This runs the device until the user presses q (or the process is interrupted).
        await device.run()
    finally:
        await server.stop()
