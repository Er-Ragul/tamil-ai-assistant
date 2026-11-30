import { describe, expect, it } from "vitest";
import {
  extractReadyStreamingPhrases,
  normalizeTamilForMmsTts,
  numberToTamil,
  splitIntoTtsChunks,
} from "./tamilNormalizer";
import { encodeWavFromFloat32, downsampleLinear } from "./audioCapture";

describe("Tamil MMS-TTS Normalizer", () => {
  it("converts numbers including 3 and 8 safely into spoken Tamil", () => {
    expect(numberToTamil(38)).toBe("முப்பத்தி எட்டு");
    const norm = normalizeTamilForMmsTts("இன்று தேதி 27, நேரம் 10:30. WiFi 80% ok!");
    expect(norm).not.toMatch(/[0-9]/);
    expect(norm).toContain("இருபத்தி ஏழு");
    expect(norm).toContain("பத்து மணி முப்பது நிமிடம்");
    expect(norm).toContain("எண்பது சதவீதம்");
    expect(norm).toContain("வைபை");
  });

  it("splits long responses into sentence chunks", () => {
    const chunks = splitIntoTtsChunks("வணக்கம்! இன்று நல்ல நாள். உங்களுக்கு என்ன உதவி வேண்டும்?");
    expect(chunks.length).toBe(3);
  });

  it("preserves prosody punctuation when supported by Rasa-13 vocab", () => {
    const rasaAllowed = new Set(Array.from(" ,.?!அஆஇஈஉஊஎஏஐஒஓகஙசஜஞடணதநனபமயரறலளழவஷஸஹாிீுூெேைொோௌ்"));
    const norm = normalizeTamilForMmsTts("ஹலோ, நான் சாரா பேசுறேன்; எப்படி ஹெல்ப் பண்ணலாம்?", rasaAllowed);
    expect(norm).toBe("ஹலோ, நான் சாரா பேசுறேன், எப்படி ஹெல்ப் பண்ணலாம்?");
    expect(normalizeTamilForMmsTts("...?!", rasaAllowed)).toBe("");
  });

  it("streams first phrase after 2-3 complete words without splitting partial words", () => {
    const partial = extractReadyStreamingPhrases("ஹலோ, நான் ராகுல்", true);
    expect(partial.ready).toEqual([]);
    expect(partial.remaining).toBe("ஹலோ, நான் ராகுல்");

    const complete = extractReadyStreamingPhrases("ஹலோ, நான் ராகுல்ஸ் ", true);
    expect(complete.ready).toEqual(["ஹலோ, நான் ராகுல்ஸ்"]);
    expect(complete.remaining).toBe("");
  });
});

describe("Web Audio helpers", () => {
  it("downsamples 48kHz to 16kHz and encodes valid RIFF WAV", async () => {
    const src48k = new Float32Array(4800).fill(0.25);
    const pcm16k = downsampleLinear(src48k, 48000, 16000);
    expect(pcm16k.length).toBe(1600);
    const blob = encodeWavFromFloat32(pcm16k, 16000);
    expect(blob.size).toBe(44 + 1600 * 2);
  });
});
