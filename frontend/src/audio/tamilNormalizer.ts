/**
 * Tamil Unicode text normalizer for naklitechie/mms-tts-ta-ONNX in the browser.
 *
 * Mirrors backend/app/services/tamil_normalizer.py so browser ONNX Runtime Web
 * and local Python ONNX Runtime produce identical, OOV-free token streams:
 * - Expands digits/times/percentages into spoken Tamil (avoiding '3'=pad_id=0 and missing '8').
 * - Transliterates common English/Tanglish terms into natural Tamil script.
 * - Preserves Tamil Unicode characters (NFC) strictly within vocab.json.
 */

const ONES: Record<number, string> = {
  0: "பூஜ்யம்",
  1: "ஒன்று",
  2: "இரண்டு",
  3: "மூன்று",
  4: "நான்கு",
  5: "ஐந்து",
  6: "ஆறு",
  7: "ஏழு",
  8: "எட்டு",
  9: "ஒன்பது",
  10: "பத்து",
  11: "பதினொன்று",
  12: "பன்னிரண்டு",
  13: "பதிமூன்று",
  14: "பதினான்கு",
  15: "பதினைந்து",
  16: "பதினாறு",
  17: "பதினேழு",
  18: "பதினெட்டு",
  19: "பத்தொன்பது",
};

const ENGLISH_DIGITS_TAMIL: Record<string, string> = {
  "0": "ஜீரோ",
  "1": "ஒன்",
  "2": "டூ",
  "3": "த்ரீ",
  "4": "போர்",
  "5": "பைவ்",
  "6": "சிக்ஸ்",
  "7": "செவன்",
  "8": "எய்ட்",
  "9": "நைன்",
};

const TENS: Record<number, string> = {
  20: "இருபது",
  30: "முப்பது",
  40: "நாற்பது",
  50: "ஐம்பது",
  60: "அறுபது",
  70: "எழுபது",
  80: "எண்பது",
  90: "தொண்ணூறு",
};

const TENS_COMBINE: Record<number, string> = {
  20: "இருபத்தி",
  30: "முப்பத்தி",
  40: "நாற்பத்தி",
  50: "ஐம்பத்தி",
  60: "அறுபத்தி",
  70: "எழுபத்தி",
  80: "எண்பத்தி",
  90: "தொண்ணூற்றி",
};

const HUNDREDS: Record<number, string> = {
  1: "நூறு",
  2: "இருநூறு",
  3: "முன்னூறு",
  4: "நானூறு",
  5: "ஐநூறு",
  6: "அறுநூறு",
  7: "எழுநூறு",
  8: "எண்ணூறு",
  9: "தொள்ளாயிரம்",
};

const HUNDREDS_COMBINE: Record<number, string> = {
  1: "நூற்றி",
  2: "இருநூற்றி",
  3: "முன்னூற்றி",
  4: "நானூற்றி",
  5: "ஐநூற்றி",
  6: "அறுநூற்றி",
  7: "எழுநூற்றி",
  8: "எண்ணூற்றி",
  9: "தொள்ளாயிரத்தி",
};

const TECH_WORDS: Record<string, string> = {
  vanakkam: "வணக்கம்",
  nandri: "நன்றி",
  eppadi: "எப்படி",
  irukinga: "இருக்கீங்க",
  nalla: "நல்லா",
  romba: "ரொம்ப",
  inniku: "இன்னைக்கு",
  naalaiku: "நாளைக்கு",
  sollu: "சொல்லு",
  sollunga: "சொல்லுங்க",
  ai: "ஏ ஐ",
  cpu: "சி பி யூ",
  gpu: "ஜி பி யூ",
  ram: "ராம்",
  gb: "ஜி பி",
  mb: "எம் பி",
  wifi: "வைபை",
  "wi-fi": "வைபை",
  router: "ரவுட்டர்",
  restart: "ரீஸ்டார்ட்",
  network: "நெட்வொர்க்",
  internet: "இன்டர்நெட்",
  computer: "கம்ப்யூட்டர்",
  laptop: "லேப்டாப்",
  phone: "போன்",
  mobile: "மொபைல்",
  email: "இமெயில்",
  message: "மெசேஜ்",
  google: "கூகுள்",
  gemma: "ஜெம்மா",
  python: "பைதான்",
  linux: "லினக்ஸ்",
  windows: "விண்டோஸ்",
  chrome: "குரோம்",
  browser: "பிரவுசர்",
  software: "சாப்ட்வேர்",
  update: "அப்டேட்",
  reminder: "ரிமைண்டர்",
  language: "லாங்குவேஜ்",
  assistant: "அசிஸ்டன்ட்",
  hello: "ஹலோ",
  hi: "ஹாய்",
  ok: "ஓகே",
  okay: "ஓகே",
  thanks: "தாங்க்ஸ்",
  thank: "தாங்க்",
  sorry: "சாரி",
  please: "ப்ளீஸ்",
  time: "டைம்",
  date: "டேட்",
  today: "டுடே",
  weather: "வெதர்",
  tamil: "தமிழ்",
  english: "இங்கிலீஷ்",
  voice: "வாய்ஸ்",
  mic: "மைக்",
  microphone: "மைக்ரோபோன்",
  audio: "ஆடியோ",
  video: "வீடியோ",
  server: "சர்வர்",
  local: "லோக்கல்",
  model: "மாடல்",
  app: "ஆப்",
  coffee: "காபி",
  tea: "டீ",
  bus: "பஸ்",
  train: "டிரெயின்",
  office: "ஆபீஸ்",
  school: "ஸ்கூல்",
  college: "காலேஜ்",
  hospital: "ஹாஸ்பிடல்",
  doctor: "டாக்டர்",
  appointment: "அப்பாயிண்ட்மென்ட்",
  booking: "புக்கிங்",
  confirm: "கன்பார்ம்",
  correct: "கரெக்ட்",
  verify: "வெரிபை",
  details: "டீடெயில்ஸ்",
  patient: "பேஷண்ட்",
  checkup: "செக்கப்",
  fever: "பீவர்",
  headache: "ஹெடேக்",
  pain: "பெயின்",
  number: "நம்பர்",
  zero: "ஜீரோ",
  one: "ஒன்",
  two: "டூ",
  three: "த்ரீ",
  four: "போர்",
  five: "பைவ்",
  six: "சிக்ஸ்",
  seven: "செவன்",
  eight: "எய்ட்",
  nine: "நைன்",
  morning: "மார்னிங்",
  evening: "ஈவினிங்",
  night: "நைட்",
  good: "குட்",
  am: "ஏ எம்",
  pm: "பி எம்",
};

const VOWELS_INDEP: [string, string][] = [
  ["aa", "ஆ"], ["ee", "ஈ"], ["oo", "ஊ"], ["ai", "ஐ"], ["au", "ஔ"], ["ou", "ஔ"],
  ["a", "அ"], ["i", "இ"], ["u", "உ"], ["e", "எ"], ["o", "ஒ"],
];

const VOWEL_SIGNS: [string, string][] = [
  ["aa", "ா"], ["ee", "ீ"], ["oo", "ூ"], ["ai", "ை"], ["au", "ௌ"], ["ou", "ௌ"],
  ["a", ""], ["i", "ி"], ["u", "ு"], ["e", "ெ"], ["o", "ொ"],
];

const CONSONANTS: [string, string][] = [
  ["ng", "ங"], ["nj", "ஞ"], ["ny", "ஞ"], ["sh", "ஷ"], ["ch", "ச"],
  ["th", "த"], ["dh", "த"], ["kh", "க"], ["gh", "க"], ["ph", "ப"],
  ["bh", "ப"], ["zh", "ழ"], ["ck", "க"],
  ["k", "க"], ["c", "க"], ["g", "க"], ["q", "க"],
  ["s", "ச"], ["z", "ஸ"], ["j", "ஜ"],
  ["t", "ட"], ["d", "ட"], ["n", "ன"],
  ["p", "ப"], ["b", "ப"], ["f", "ப"],
  ["m", "ம"], ["y", "ய"], ["r", "ர"],
  ["l", "ல"], ["v", "வ"], ["w", "வ"], ["h", "ஹ"],
];

export const SUPPORTED_TAMIL_CHARS = new Set(
  Array.from(" 'அஆஇஈஉஊஎஏஐஒஓகஙசஜஞடணதநனபமயரறலளழவஷஸஹாிீுூெேைொோௌ்")
);

export function numberToTamil(n: number): string {
  if (n < 0) return `மைனஸ் ${numberToTamil(-n)}`;
  if (n < 20) return ONES[n] ?? "";
  if (n < 100) {
    const tens = Math.floor(n / 10) * 10;
    const rem = n % 10;
    return rem === 0 ? TENS[tens] : `${TENS_COMBINE[tens]} ${ONES[rem]}`;
  }
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const rem = n % 100;
    return rem === 0 ? HUNDREDS[h] : `${HUNDREDS_COMBINE[h]} ${numberToTamil(rem)}`;
  }
  if (n < 100000) {
    const th = Math.floor(n / 1000);
    const rem = n % 1000;
    if (th === 1 && rem === 0) return "ஆயிரம்";
    if (th === 1) return `ஆயிரத்தி ${numberToTamil(rem)}`;
    if (rem === 0) return `${numberToTamil(th)} ஆயிரம்`;
    return `${numberToTamil(th)} ஆயிரத்தி ${numberToTamil(rem)}`;
  }
  return Array.from(String(n))
    .map((d) => ONES[Number(d)] ?? "")
    .join(" ");
}

function transliterateLatinWord(word: string): string {
  const low = word.toLowerCase().replace(/^-+|-+$/g, "");
  if (!low) return "";
  if (TECH_WORDS[low]) return TECH_WORDS[low];
  let out = "";
  let i = 0;
  const n = low.length;
  while (i < n) {
    if (low[i] === "x") {
      out += "க்ஸ்";
      i += 1;
      continue;
    }
    const cons = CONSONANTS.find(([pat]) => low.startsWith(pat, i));
    if (cons) {
      let [pat, taC] = cons;
      if (pat === "n" && i === 0) taC = "ந";
      i += pat.length;
      if (i < n && pat.length === 1 && low[i] === pat) {
        out += taC + "்";
        continue;
      }
      const vsign = VOWEL_SIGNS.find(([vp]) => low.startsWith(vp, i));
      if (vsign) {
        if (vsign[0] === "e" && i + 1 === n && n > 3) {
          out += taC + "்";
          i += 1;
        } else {
          out += taC + vsign[1];
          i += vsign[0].length;
        }
      } else {
        out += taC + "்";
      }
      continue;
    }
    const vind = VOWELS_INDEP.find(([vp]) => low.startsWith(vp, i));
    if (vind) {
      out += vind[1];
      i += vind[0].length;
      continue;
    }
    i += 1;
  }
  return out;
}

export function normalizeTamilForMmsTts(
  text: string,
  allowedChars: Set<string> = SUPPORTED_TAMIL_CHARS
): string {
  if (!text) return "";

  let s = text.normalize("NFC");
  s = s.replace(/ஃப/g, "ப").replace(/ஃஜ/g, "ஜ").replace(/ஃ/g, "ஹ");
  s = s.replace(/ஶ்ரீ/g, "ஸ்ரீ").replace(/ஶ/g, "ஷ");

  s = s.replace(/(\d+)\s*%/g, (_, d) => `${numberToTamil(Number(d))} சதவீதம்`);
  s = s.replace(
    /\b(\d{1,2}):(\d{2})\b/g,
    (_, h, m) => `${numberToTamil(Number(h))} மணி ${numberToTamil(Number(m))} நிமிடம்`
  );
  s = s.replace(/\b\d+(?:\.\d+)?\b/g, (token) => {
    if (token.includes(".")) {
      const [l, r] = token.split(".", 2);
      const left = /^\d+$/.test(l) ? numberToTamil(Number(l)) : "";
      const right = Array.from(r)
        .filter((d) => /\d/.test(d))
        .map((d) => ONES[Number(d)])
        .join(" ");
      return `${left} புள்ளி ${right}`.trim();
    }
    if (token.length >= 7) {
      const spoken = Array.from(token).map((d) => ENGLISH_DIGITS_TAMIL[d] ?? ONES[Number(d)]);
      if (spoken.length === 10) {
        return `${spoken.slice(0, 5).join(" ")}, ${spoken.slice(5).join(" ")}`;
      }
      return spoken.join(" ");
    }
    if ((token.length > 1 && token.startsWith("0")) || token.length > 5) {
      return Array.from(token)
        .map((d) => ONES[Number(d)])
        .join(" ");
    }
    return numberToTamil(Number(token));
  });

  s = s.replace(/[A-Za-z]+(?:-[A-Za-z]+)*/g, (w) => transliterateLatinWord(w));

  const supportsProsodyPunct =
    allowedChars.has(",") || allowedChars.has(".") || allowedChars.has("?") || allowedChars.has("!");

  if (supportsProsodyPunct) {
    s = s.replace(/\.{2,}|…+/g, ".");
    s = s.replace(/।/g, ".");
    s = s.replace(/[;:—–]+/g, ", ");
    s = s.replace(/[()[\]{}"'“”‘’/\\|\-]+/g, " ");
    s = s.replace(/([,.!?])\1+/g, "$1");
    s = s.replace(/\s*([,.!?])\s*/g, "$1 ");
  } else {
    s = s.replace(/[.,!?;:()[\]{}"'“”‘’/\\|—–\-…।]+/g, " ");
  }

  let filtered = "";
  for (const ch of s) {
    if (allowedChars.has(ch)) filtered += ch;
  }
  const cleaned = filtered
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[ ,.!?]+/, "")
    .replace(/[ ,]+$/, "");
  if (supportsProsodyPunct && !/[\u0B80-\u0BFF]/.test(cleaned)) {
    return "";
  }
  return cleaned;
}

export function splitIntoTtsChunks(text: string, maxChars = 180): string[] {
  if (!text || !text.trim()) return [];
  const rawSentences = text.trim().split(/(?<=[.!?।])\s+|\n+/);
  const chunks: string[] = [];

  for (const raw of rawSentences) {
    const sent = raw.trim();
    if (!sent) continue;
    if (sent.length <= maxChars) {
      chunks.push(sent);
    } else {
      const parts = sent.split(/(?<=,)\s+/);
      let buf = "";
      for (const p of parts) {
        if (buf.length + p.length + 1 <= maxChars) {
          buf = `${buf} ${p}`.trim();
        } else {
          if (buf) chunks.push(buf);
          buf = p;
        }
      }
      if (buf) chunks.push(buf);
    }
  }
  return chunks;
}

const STREAM_SENTENCE_RE = /([.!?।]+\s+|\n+)/;
const STREAM_CLAUSE_RE = /([,;]+\s+)/;

/**
 * Extract real-time spoken Tamil phrases from a streaming LLM delta buffer.
 * Flushes after 2–3 complete words on the first chunk for instant audio start,
 * then prefers natural punctuation boundaries or ~6 complete words afterwards.
 */
export function extractReadyStreamingPhrases(
  buffer: string,
  isFirst = false,
  firstChunkWords = 3,
  nextChunkWords = 6,
  maxClauseChars = 80
): { ready: string[]; remaining: string } {
  const ready: string[] = [];
  let remaining = buffer;
  let firstPending = isFirst;

  while (remaining.length > 0) {
    const sentMatch = STREAM_SENTENCE_RE.exec(remaining);
    if (sentMatch) {
      const end = sentMatch.index + sentMatch[0].length;
      const candidate = remaining.slice(0, end).trim();
      if (candidate && /\S/.test(candidate)) {
        ready.push(candidate);
        remaining = remaining.slice(end);
        firstPending = false;
        continue;
      }
    }

    const clauseMatch = STREAM_CLAUSE_RE.exec(remaining);
    if (clauseMatch) {
      const end = clauseMatch.index + clauseMatch[0].length;
      const candidate = remaining.slice(0, end).trim();
      if (candidate.split(/\s+/).filter(Boolean).length >= 2) {
        ready.push(candidate);
        remaining = remaining.slice(end);
        firstPending = false;
        continue;
      }
    }

    const wordMatches = Array.from(remaining.matchAll(/\S+/g));
    const endsWithSpace = /\s$/.test(remaining);
    const completeCount = endsWithSpace ? wordMatches.length : Math.max(0, wordMatches.length - 1);
    const targetWords = firstPending ? firstChunkWords : nextChunkWords;

    if (completeCount >= targetWords) {
      const m = wordMatches[targetWords - 1];
      const splitEnd = (m.index ?? 0) + m[0].length;
      const candidate = remaining.slice(0, splitEnd).trim();
      if (candidate) {
        ready.push(candidate);
        remaining = remaining.slice(splitEnd).trimStart();
        firstPending = false;
        continue;
      }
    }

    if (remaining.length >= maxClauseChars && completeCount >= 2) {
      const m = wordMatches[completeCount - 1];
      const splitEnd = (m.index ?? 0) + m[0].length;
      const candidate = remaining.slice(0, splitEnd).trim();
      if (candidate) {
        ready.push(candidate);
        remaining = remaining.slice(splitEnd).trimStart();
        firstPending = false;
        continue;
      }
    }

    break;
  }

  return { ready, remaining };
}
