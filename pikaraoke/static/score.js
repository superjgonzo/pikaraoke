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

// A strip holds six numbers: five different ones, then the first one again.
// While spinning it slides through the first five and jumps back to the start,
// which is invisible because the sixth number matches the first. To land, the
// sixth is swapped for the score's digit and the strip rolls on to it.
//
// The strip is kept this short on purpose. A Raspberry Pi can slide a small
// picture smoothly, but a strip of all ten digits at this size is several
// screens tall, and the Pi stuttered drawing it as it went past.
const NUMBERS_ON_A_STRIP = 6;
// How long a reel takes to roll to a stop on its final number.
const REEL_LANDING_MS = 500;

function wait(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

// How far up to slide a strip so that the number in `position` shows.
function reelOffset(position) {
  return `translateY(-${(position / NUMBERS_ON_A_STRIP) * 100}%)`;
}

// Five different digits in a random order, then the first one again.
function numbersForAStrip() {
  const digits = [..."0123456789"].sort(() => Math.random() - 0.5);
  const firstFive = digits.slice(0, NUMBERS_ON_A_STRIP - 1);
  return [...firstFive, firstFive[0]];
}

function buildReel() {
  const reel = document.createElement("span");
  reel.className = "score-reel";
  const strip = document.createElement("span");
  strip.className = "score-reel-strip is-spinning";
  for (const number of numbersForAStrip()) {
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
    // Shown when a number would have finished rolling, so it lands on the
    // drum roll's final hit just as a score does.
    await wait(REEL_LANDING_MS);
    scoreNumber.textContent = text;
    return;
  }
  // A perfect 100 needs a third reel.
  if (scoreNumber.children.length !== text.length) {
    showSpinningReels(scoreNumber, text.length);
  }

  [...text].forEach((digit, i) => {
    const strip = scoreNumber.children[i].firstElementChild;
    // The score's digit goes in the last place on the strip, so every reel
    // rolls the strip's full length before it stops.
    strip.lastElementChild.textContent = digit;
    const restingPlace = reelOffset(NUMBERS_ON_A_STRIP - 1);
    // Where the spin has got to right now, so the roll carries on from there
    // and does not jump back to the top first.
    const spinningPosition = getComputedStyle(strip).transform;
    const rollFrom =
      spinningPosition && spinningPosition !== "none" ? spinningPosition : reelOffset(0);
    strip.classList.remove("is-spinning");
    strip.style.transform = restingPlace;
    // Roll to a stop. (Older browsers without animate() just snap to it.)
    if (strip.animate) {
      strip.animate([{ transform: rollFrom }, { transform: restingPlace }], {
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
      measured: realScore?.measured ?? null,
    };
  }
  const value = realScore.total;
  const data = getScoreData(value);
  if (realScore.personal_best) {
    data.review = PikaraokeConfig.translations.newPersonalBest;
  }
  return {
    value,
    text: String(value).padStart(2, "0"),
    ...data,
    measured: realScore.measured ?? null,
  };
}

// ---- Showing the working ---------------------------------------------------
//
// Under the score go the measurements it came from, so it is not a mystery
// number. They are put in plain words, for people who don't read music: how
// much of the singing used the song's notes, how many notes hit spot on, and
// how long the singer sang for.

// 96 -> "1:36"
function asMinutesAndSeconds(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
}

// The lines to show for one score's measurements, each {label, value, detail}.
// No measurements (scoring off) means no lines.
function breakdownLines(measured) {
  if (!measured) {
    return [];
  }
  const t = PikaraokeConfig.translations;
  const lines = [];

  // Only a judged song has notes to talk about.
  const wasJudged = measured.notes_held !== null && measured.notes_held !== undefined;
  if (wasJudged) {
    // The song's notes are known once its key has been worked out, which
    // happens in the background the first time a song is played.
    const songIsKnown = measured.percent_in_key !== null;
    lines.push({
      label: t.rightNotesLabel,
      value: songIsKnown ? `${measured.percent_in_key}%` : "?",
      detail: songIsKnown ? t.rightNotesDetail : t.stillLearningSong,
    });
    lines.push({
      label: t.spotOnLabel,
      value: `${measured.notes_spot_on}/${measured.notes_held}`,
      detail: t.spotOnDetail,
    });
  }
  lines.push({
    label: t.sangForLabel,
    value: asMinutesAndSeconds(measured.seconds_sung),
    detail: t.sangForDetail.replace("{song}", asMinutesAndSeconds(measured.song_seconds)),
  });
  return lines;
}

// Fill `container` with one score's breakdown. Compact puts each measurement
// on one line, for under a duet's two scores.
function showBreakdown(container, measured, compact = false) {
  // Bulma's layout helpers: a column of label, number and words, or one line.
  const layout = compact
    ? "is-flex is-align-items-baseline"
    : "is-flex is-flex-direction-column is-align-items-center has-text-centered";
  container.replaceChildren();
  for (const line of breakdownLines(measured)) {
    const item = document.createElement("div");
    item.className = `score-breakdown-item ${layout}`;
    for (const [part, text] of [["label", line.label], ["value", line.value], ["detail", line.detail]]) {
      const element = document.createElement("span");
      element.className = `score-breakdown-${part}`;
      element.textContent = text;
      item.appendChild(element);
    }
    container.appendChild(item);
  }
}

// ---- Duets ------------------------------------------------------------------

// What to show for the server's answer: one score, or two after a duet (mic 1
// first). Each can be a personal best: mic 2's is saved for a named partner.
function scoresToShow(realScore) {
  const firstMic = resolveScoreDisplay(realScore);
  const secondMic = realScore?.second_mic;
  if (!secondMic) {
    return [firstMic];
  }
  return [firstMic, resolveScoreDisplay(secondMic)];
}

// The names over a duet's two scores: the two singers when a partner was
// named, otherwise just "Mic 1" and "Mic 2".
function duetLabels(realScore) {
  const t = PikaraokeConfig.translations;
  const partner = realScore?.second_mic?.singer;
  return partner ? [realScore.singer, partner] : [t.mic1, t.mic2];
}

// A named duet's team score, between the two singers' scores.
function showTogether(numbers, together) {
  const part = document.createElement("div");
  part.className =
    "score-together is-flex is-flex-direction-column is-align-items-center is-justify-content-center";
  const label = document.createElement("div");
  label.className = "score-together-label";
  label.textContent = PikaraokeConfig.translations.together;
  const value = document.createElement("div");
  value.className = "score-together-value";
  value.textContent = String(together);
  part.append(label, value);
  const secondMic = numbers[1].parentElement;
  secondMic.parentElement.insertBefore(part, secondMic);
}

// The score that sets the cheer: the higher one, or mic 1's on a tie.
function higherOf(shown) {
  const valueOf = (score) => score.value ?? -1;
  return shown.reduce((best, score) => (valueOf(score) > valueOf(best) ? score : best));
}

// Split the score area into two labelled numbers, each with spinning reels.
// Returns the two number elements, mic 1's first.
function showDuetNumbers(scoreNumber, labels) {
  scoreNumber.replaceChildren();
  scoreNumber.classList.add("is-duet");
  return labels.map((labelText) => {
    const part = document.createElement("div");
    part.className = "score-duet-part is-flex is-flex-direction-column is-align-items-center";
    const label = document.createElement("div");
    label.className = "score-duet-label";
    label.textContent = labelText;
    const number = document.createElement("div");
    number.className = "score-duet-number is-flex";
    showSpinningReels(number);
    part.append(label, number);
    scoreNumber.appendChild(part);
    return number;
  });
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
  scoreNumber.classList.remove("is-duet");
  showSpinningReels(scoreNumber);
  scoreElement.show();

  // Step 2: wait for the score. Nobody knows how long judging will take, so
  // the drum roll does not start until the answer is in. That way the roll's
  // final hit always lands on the reveal. (With scoring off this is instant.)
  // After a duet, the one spinning number becomes two, one per mic.
  const realScore = await realScorePromise;
  const shown = scoresToShow(realScore);
  const isDuet = shown.length === 2;
  const numbers = isDuet ? showDuetNumbers(scoreNumber, duetLabels(realScore)) : [scoreNumber];
  const finalScore = higherOf(shown);

  // Step 3: the drum roll, with the reels stopping on its final hit.
  drums.volume = 0.3;
  drums.play().catch((e) => console.log("Drum roll blocked", e));
  await wait(DRUM_ROLL_MS - REEL_LANDING_MS);
  await Promise.all(shown.map((score, i) => landReelsOn(numbers[i], score.text)));

  // Show the working: under the score, or under each mic's score in a duet.
  const breakdown = document.getElementById("score-breakdown");
  breakdown.replaceChildren();
  if (isDuet) {
    shown.forEach((score, i) => {
      const underThisMic = document.createElement("div");
      underThisMic.className = "score-breakdown is-compact";
      showBreakdown(underThisMic, score.measured, true);
      numbers[i].parentElement.appendChild(underThisMic);
    });
  } else {
    showBreakdown(breakdown, finalScore.measured);
  }

  // In a duet, light up the winner (nobody on a tie), and for a named duet
  // show their team score between the two.
  if (isDuet && shown[0].value !== shown[1].value) {
    numbers[shown.indexOf(finalScore)].parentElement.classList.add("is-higher");
  }
  if (isDuet && realScore?.together != null) {
    showTogether(numbers, realScore.together);
  }

  // Step 4: the verdict.
  if (finalScore.value === null) {
    // No score: show the nudge for a few seconds, no applause.
    scoreReviewElement.text(finalScore.review);
    await wait(5000);
  } else {
    await celebrateScore(
      finalScore.value,
      scoreReviewElement,
      finalScore,
      applause[finalScore.applause]
    );
  }
  scoreReviewElement.text("");
  breakdown.replaceChildren();
  scoreElement.hide();
}
