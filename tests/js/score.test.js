// Tests for the score screen's choice of what to show: the real score when the
// server judged the song, the original random score when scoring is off.
//
// score.js is a plain top-level <script>, so it is evaluated here with the
// globals it reads stubbed, and the functions under test returned out of it.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";

const SCORE_JS = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
  "..",
  "pikaraoke",
  "static",
  "score.js",
);

function loadScoreJs(socket) {
  const PikaraokeConfig = {
    translations: {
      noScore: "Sing more",
      newPersonalBest: "New best!",
      inKeyLabel: "In key",
      inKeyDetail: "in {key}",
      keyUnknown: "key unknown",
      inTuneLabel: "In tune",
      inTuneDetail: "off, over {notes} notes",
      singingLabel: "Singing",
      singingDetail: "of a {song} song",
    },
  };
  const scoreReviews = { low: ["low"], mid: ["mid"], high: ["high"] };
  const factory = new Function(
    "socket",
    "PikaraokeConfig",
    "scoreReviews",
    `${readFileSync(SCORE_JS, "utf8")}
     return { resolveScoreDisplay, requestRealScore, showSpinningReels, landReelsOn,
              scoresToShow, higherOf, showDuetNumbers, breakdownLines };`,
  );
  return factory(socket, PikaraokeConfig, scoreReviews);
}

describe("resolveScoreDisplay", () => {
  const { resolveScoreDisplay } = loadScoreJs({});

  it("shows the real score with its tier's applause", () => {
    const shown = resolveScoreDisplay({ total: 87, personal_best: false });
    expect(shown).toMatchObject({ value: 87, text: "87", applause: "applause-h.mp3" });
    expect(shown.review).toBe("high");
  });

  it("pads a low score and picks the low tier", () => {
    expect(resolveScoreDisplay({ total: 7 })).toMatchObject({
      text: "07",
      applause: "applause-l.mp3",
    });
  });

  it("celebrates a new personal best", () => {
    expect(resolveScoreDisplay({ total: 55, personal_best: true }).review).toBe("New best!");
  });

  it("shows a dash when the song went unjudged", () => {
    for (const unjudged of [null, { total: null }]) {
      expect(resolveScoreDisplay(unjudged)).toMatchObject({
        value: null,
        text: "--",
        review: "Sing more",
      });
    }
  });

  it("keeps the original random score when scoring is off", () => {
    const shown = resolveScoreDisplay(undefined);
    expect(shown.value).toBeGreaterThanOrEqual(0);
    expect(shown.value).toBeLessThan(100);
  });
});

describe("requestRealScore", () => {
  function replyingSocket(reply) {
    return { emit: vi.fn((_event, _id, ack) => ack(reply)) };
  }

  it("asks for the ended playback and resolves to its score", async () => {
    const socket = replyingSocket({ enabled: true, score: { total: 90 } });
    const { requestRealScore } = loadScoreJs(socket);
    await expect(requestRealScore("PB1")).resolves.toEqual({ total: 90 });
    expect(socket.emit).toHaveBeenCalledWith("score_performance", "PB1", expect.any(Function));
  });

  it("resolves undefined when scoring is off", async () => {
    const { requestRealScore } = loadScoreJs(replyingSocket({ enabled: false, score: null }));
    await expect(requestRealScore("PB1")).resolves.toBeUndefined();
  });

  it("gives up with no score when the server never answers", async () => {
    vi.useFakeTimers();
    try {
      const { requestRealScore } = loadScoreJs({ emit: vi.fn() });
      const pending = requestRealScore("PB1");
      vi.advanceTimersByTime(12000);
      await expect(pending).resolves.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("the spinning digits", () => {
  const { showSpinningReels, landReelsOn } = loadScoreJs({});

  // What the reels show once stopped: the number each strip has slid up to.
  function numbersShowing(scoreNumber) {
    return [...scoreNumber.children]
      .map((reel) => {
        const strip = reel.firstElementChild;
        const percentUp = parseFloat(strip.style.transform.match(/-([\d.]+)%/)[1]);
        const position = Math.round((percentUp / 100) * strip.children.length);
        return strip.children[position].textContent;
      })
      .join("");
  }

  async function land(scoreNumber, text) {
    vi.useFakeTimers();
    try {
      const landing = landReelsOn(scoreNumber, text);
      vi.advanceTimersByTime(500);
      await landing;
    } finally {
      vi.useRealTimers();
    }
  }

  it("starts with two reels spinning", () => {
    const scoreNumber = document.createElement("div");
    showSpinningReels(scoreNumber);
    const strips = scoreNumber.querySelectorAll(".score-reel-strip.is-spinning");
    expect(strips).toHaveLength(2);
  });

  it("stops on the score", async () => {
    const scoreNumber = document.createElement("div");
    showSpinningReels(scoreNumber);
    await land(scoreNumber, "07");
    expect(numbersShowing(scoreNumber)).toBe("07");
    expect(scoreNumber.querySelectorAll(".is-spinning")).toHaveLength(0);
  });

  it("adds a third reel for a perfect 100", async () => {
    const scoreNumber = document.createElement("div");
    showSpinningReels(scoreNumber);
    await land(scoreNumber, "100");
    expect(numbersShowing(scoreNumber)).toBe("100");
  });

  it("replaces the reels with a dash when there is no score", async () => {
    const scoreNumber = document.createElement("div");
    showSpinningReels(scoreNumber);
    await land(scoreNumber, "--");
    expect(scoreNumber.textContent).toBe("--");
    expect(scoreNumber.children).toHaveLength(0);
  });

  it("shows the dash when a score would have stopped rolling, not before", async () => {
    vi.useFakeTimers();
    try {
      const scoreNumber = document.createElement("div");
      showSpinningReels(scoreNumber);
      const landing = landReelsOn(scoreNumber, "--");
      vi.advanceTimersByTime(499);
      expect(scoreNumber.textContent).not.toBe("--");
      vi.advanceTimersByTime(1);
      await landing;
      expect(scoreNumber.textContent).toBe("--");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("duets", () => {
  const { scoresToShow, higherOf, showDuetNumbers } = loadScoreJs({});

  it("shows one score after a solo", () => {
    expect(scoresToShow({ total: 70, second_mic: null })).toHaveLength(1);
  });

  it("shows both mics after a duet, mic 1 first", () => {
    const shown = scoresToShow({ total: 40, personal_best: true, second_mic: { total: 81 } });
    expect(shown.map((score) => score.text)).toEqual(["40", "81"]);
    expect(shown[0].review).toBe("New best!");
  });

  it("cheers for the higher score, and for mic 1 on a tie", () => {
    const duet = scoresToShow({ total: 40, second_mic: { total: 81 } });
    expect(higherOf(duet).value).toBe(81);
    const tie = scoresToShow({ total: 60, second_mic: { total: 60 } });
    expect(higherOf(tie)).toBe(tie[0]);
  });

  it("splits the score area into two spinning numbers", () => {
    const scoreNumber = document.createElement("div");
    const numbers = showDuetNumbers(scoreNumber, ["Mic 1", "Mic 2"]);
    expect(numbers).toHaveLength(2);
    expect([...scoreNumber.querySelectorAll(".score-duet-label")].map((l) => l.textContent))
      .toEqual(["Mic 1", "Mic 2"]);
    expect(numbers[0].querySelectorAll(".is-spinning")).toHaveLength(2);
  });
});

describe("the measurements under the score", () => {
  const { breakdownLines } = loadScoreJs({});
  const measured = {
    seconds_sung: 96,
    song_seconds: 220,
    notes_held: 84,
    percent_in_key: 72,
    key: "D#",
    cents_off: 18,
  };

  it("shows the key, the pitch and the singing time", () => {
    expect(breakdownLines(measured)).toEqual([
      { label: "In key", value: "72%", detail: "in D#" },
      { label: "In tune", value: "18\u00a2", detail: "off, over 84 notes" },
      { label: "Singing", value: "1:36", detail: "of a 3:40 song" },
    ]);
  });

  it("says so when the song's key is not known yet", () => {
    const [inKey] = breakdownLines({ ...measured, percent_in_key: null, key: null });
    expect(inKey).toMatchObject({ value: "?", detail: "key unknown" });
  });

  it("shows only the singing time when there was too little to judge", () => {
    const lines = breakdownLines({ ...measured, percent_in_key: null, cents_off: null });
    expect(lines.map((line) => line.label)).toEqual(["Singing"]);
  });

  it("shows nothing when scoring is off", () => {
    expect(breakdownLines(null)).toEqual([]);
  });
});
