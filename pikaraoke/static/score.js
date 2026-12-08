function getScoreData(scoreValue) {
  function randomPhrase(phrases) {
    return phrases[Math.floor(Math.random() * phrases.length)];
  }

  if (scoreValue < 30) {
    return { applause: "applause-l.mp3", review: randomPhrase(scoreReviews.low) };
  } else if (scoreValue < 60) {
    return { applause: "applause-m.mp3", review: randomPhrase(scoreReviews.mid) };
  } else {
    return { applause: "applause-h.mp3", review: randomPhrase(scoreReviews.high) };
  }
}

function getScoreValue() {
  const random = Math.random();
  const bias = 2; // adjust this value to control the bias
  const scoreValue = Math.pow(random, 1 / bias) * 99;
  return Math.floor(scoreValue);
}

// ---- The spinning digits ---------------------------------------------------
//
// Each digit of the score is a "reel", like one wheel of a slot machine: a tall
// strip of numbers sliding upwards behind a window one digit high.
//
// CSS does the sliding (see "Score screen" in jereoke.css). The browser can
// keep that smooth on a Raspberry Pi even while the page is busy, which
// swapping the text ten times a second could not.

// The numbers on one strip: 0-9 twice, then a 0. While spinning, the strip
// slides through the first ten and jumps back, which is invisible because the
// eleventh number is a 0 again. To land, it rolls on into the second ten.
const REEL_NUMBERS = "012345678901234567890";
// How long a reel takes to roll to a stop on its final number.
const REEL_LANDING_MS = 500;

function wait(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

// How far up to slide a strip so that the number in `position` shows.
function reelOffset(position) {
  return `translateY(-${(position / REEL_NUMBERS.length) * 100}%)`;
}

function buildReel() {
  const reel = document.createElement("span");
  reel.className = "score-reel";
  const strip = document.createElement("span");
  strip.className = "score-reel-strip is-spinning";
  for (const number of REEL_NUMBERS) {
    const cell = document.createElement("span");
    cell.textContent = number;
    strip.appendChild(cell);
  }
  reel.appendChild(strip);
  return reel;
}

// Fill the score with `howMany` spinning reels.
function showSpinningReels(scoreNumber, howMany = 2) {
  scoreNumber.replaceChildren();
  for (let i = 0; i < howMany; i++) {
    scoreNumber.appendChild(buildReel());
  }
}

// Stop the reels on `text` (for example "54"). Text that is not a number, such
// as the "--" of an unjudged song, simply replaces the reels.
async function landReelsOn(scoreNumber, text) {
  const isANumber = /^[0-9]+$/.test(text);
  if (!isANumber) {
    scoreNumber.textContent = text;
    return;
  }
  // A perfect 100 needs a third reel.
  if (scoreNumber.children.length !== text.length) {
    showSpinningReels(scoreNumber, text.length);
  }

  [...text].forEach((digit, i) => {
    const strip = scoreNumber.children[i].firstElementChild;
    // The same digit in the second run of ten, so every reel rolls a while.
    const restingPlace = reelOffset(10 + Number(digit));
    strip.classList.remove("is-spinning");
    strip.style.transform = restingPlace;
    // Roll to a stop. (Older browsers without animate() just snap to it.)
    if (strip.animate) {
      strip.animate([{ transform: reelOffset(0) }, { transform: restingPlace }], {
        duration: REEL_LANDING_MS,
        easing: "cubic-bezier(0.2, 0.8, 0.2, 1)",
      });
    }
  });
  await wait(REEL_LANDING_MS);
}

// ---- After the reveal ------------------------------------------------------

async function celebrateScore(scoreValue, scoreReviewElement, scoreData, applauseElement) {
  scoreReviewElement.text(scoreData.review);
  launchFireworkShow(scoreValue);
  // The song's end report waits behind this, so applause that never plays or
  // never finishes must not hold the score screen open. The clips run under 8s.
  const applauseTimeout = 10000;
  return new Promise((resolve) => {
    applauseElement.onended = resolve;
    setTimeout(resolve, applauseTimeout);
    applauseElement.play().catch((e) => console.log("Applause blocked", e));
  });
}

// How long the drum roll waits on the server before showing no score.
const REAL_SCORE_TIMEOUT_MS = 12000;

// Ask the server to score the song that just ended. Resolves to the score;
// null when scoring is on but has nothing to show; undefined when scoring is
// off, so the screen keeps its original random score.
function requestRealScore(playbackId) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(null), REAL_SCORE_TIMEOUT_MS);
    socket.emit("score_performance", playbackId, (reply) => {
      clearTimeout(timer);
      resolve(reply && reply.enabled ? reply.score : undefined);
    });
  });
}

// What the screen shows once the drum roll ends, in one of three cases:
//   - scoring is off (undefined): a random score, as PiKaraoke always did
//   - nothing to judge (null, or no total): "--" and a nudge to sing more
//   - a real score: that score, with a cheer if it is a personal best
function resolveScoreDisplay(realScore) {
  const scoringIsOff = realScore === undefined;
  const nothingToJudge = realScore === null || realScore?.total === null;

  if (scoringIsOff) {
    const value = getScoreValue();
    return { value, text: String(value).padStart(2, "0"), ...getScoreData(value) };
  }
  if (nothingToJudge) {
    return {
      value: null,
      text: "--",
      applause: null,
      review: PikaraokeConfig.translations.noScore,
    };
  }
  const value = realScore.total;
  const data = getScoreData(value);
  if (realScore.personal_best) {
    data.review = PikaraokeConfig.translations.newPersonalBest;
  }
  return { value, text: String(value).padStart(2, "0"), ...data };
}

// The drum roll sound is this long, and ends on a hit.
const DRUM_ROLL_MS = 4100;

async function startScore(staticPath, realScorePromise = Promise.resolve(undefined)) {
  try {
    const r = await fetch(PikaraokeConfig.scorePhrasesUrl);
    scoreReviews = await r.json();
  } catch (_e) {
    // Network failure: keep the last successfully fetched phrases
  }

  const scoreElement = $("#score");
  const scoreNumber = document.getElementById("score-number-text");
  const scoreReviewElement = $("#score-review-text");

  const drums = new Audio(staticPath + "sounds/score-drums.mp3");
  // Pre-create applause audio NOW to capture the user activation window
  // Mobile Safari only allows audio.play() within a brief window after user events.
  // All three tiers, since the score that picks one is still being worked out.
  const applause = {};
  for (const clip of ["applause-l.mp3", "applause-m.mp3", "applause-h.mp3"]) {
    applause[clip] = new Audio(staticPath + "sounds/" + clip);
  }

  // Step 1: show the screen with the numbers already spinning, quietly.
  showSpinningReels(scoreNumber);
  scoreElement.show();

  // Step 2: wait for the score. Nobody knows how long judging will take, so
  // the drum roll does not start until the answer is in. That way the roll's
  // final hit always lands on the reveal. (With scoring off this is instant.)
  const finalScore = resolveScoreDisplay(await realScorePromise);

  // Step 3: the drum roll, with the reels stopping on its final hit.
  drums.volume = 0.3;
  drums.play().catch((e) => console.log("Drum roll blocked", e));
  await wait(DRUM_ROLL_MS - REEL_LANDING_MS);
  await landReelsOn(scoreNumber, finalScore.text);

  // Step 4: the verdict.
  if (finalScore.value === null) {
    // No score: show the nudge for a few seconds, no applause.
    scoreReviewElement.text(finalScore.review);
    await wait(3000);
  } else {
    await celebrateScore(
      finalScore.value,
      scoreReviewElement,
      finalScore,
      applause[finalScore.applause]
    );
  }
  scoreReviewElement.text("");
  scoreElement.hide();
}
