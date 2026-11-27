import { describe, expect, it, vi } from "vitest";
import { MicrophoneCapture } from "./audioCapture";

describe("Microphone error handling", () => {
  it("reports clear permission-denied error when user denies mic access", async () => {
    const deniedErr = Object.assign(new Error("Permission denied"), { name: "NotAllowedError" });
    vi.stubGlobal("window", { isSecureContext: true });
    vi.stubGlobal("navigator", {
      mediaDevices: {
        getUserMedia: vi.fn().mockRejectedValue(deniedErr),
      },
    });

    const mic = new MicrophoneCapture({
      onFrame: () => {},
      onError: () => {},
    });

    await expect(mic.start()).rejects.toThrow("MICROPHONE_PERMISSION_DENIED");
    vi.unstubAllGlobals();
  });

  it("reports clear device-not-found error when no microphone exists", async () => {
    const notFoundErr = Object.assign(new Error("No mic"), { name: "NotFoundError" });
    vi.stubGlobal("window", { isSecureContext: true });
    vi.stubGlobal("navigator", {
      mediaDevices: {
        getUserMedia: vi.fn().mockRejectedValue(notFoundErr),
      },
    });

    const mic = new MicrophoneCapture({
      onFrame: () => {},
      onError: () => {},
    });

    await expect(mic.start()).rejects.toThrow("MICROPHONE_NOT_FOUND");
    vi.unstubAllGlobals();
  });
});
