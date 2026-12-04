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

async function showFinalScoreWithAudio(
  scoreTextElement,
  scoreValue,
  scoreReviewElement,
  scoreData,
  applauseElement
) {
  scoreTextElement.text(String(scoreValue).padStart(2, "0"));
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

// Rolls random digits for at least `duration`, and on until isReady() says the
// real score is in, so a slow scorer never freezes the drum roll.
async function rotateScore(scoreTextElement, duration, isReady = () => true) {
  const interval = 100;
  const startTime = performance.now();

  while (true) {
    const elapsed = performance.now() - startTime;

    if (elapsed >= duration && isReady()) break;

    const randomScore = String(Math.floor(Math.random() * 99) + 1).padStart(
      2,
      "0"
    );
    scoreTextElement.text(randomScore);

    const nextUpdate = interval - (performance.now() - (startTime + elapsed));
    await new Promise((resolve) =>
      setTimeout(resolve, Math.max(0, nextUpdate))
    );
  }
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

async function startScore(staticPath, realScorePromise = Promise.resolve(undefined)) {
  // Filled in when the server replies, which may be mid drum roll.
  let realScore;
  let realScoreArrived = false;
  realScorePromise.then((score) => {
    realScore = score;
    realScoreArrived = true;
  });

  try {
    const r = await fetch(PikaraokeConfig.scorePhrasesUrl);
    scoreReviews = await r.json();
  } catch (_e) {
    // Network failure: keep the last successfully fetched phrases
  }

  const scoreElement = $("#score");
  const scoreTextElement = $("#score-number-text");
  const scoreReviewElement = $("#score-review-text");

  const drums = new Audio(staticPath + "sounds/score-drums.mp3");
  // Pre-create applause audio NOW to capture the user activation window
  // Mobile Safari only allows audio.play() within a brief window after user events.
  // All three tiers, since the score that picks one is still being worked out.
  const applause = {};
  for (const clip of ["applause-l.mp3", "applause-m.mp3", "applause-h.mp3"]) {
    applause[clip] = new Audio(staticPath + "sounds/" + clip);
  }

  scoreElement.show();
  drums.volume = 0.3;
  drums.play();
  const drumDuration = 4100;

  await rotateScore(scoreTextElement, drumDuration, () => realScoreArrived);
  const finalScore = resolveScoreDisplay(realScore);
  if (finalScore.value === null) {
    // No score: show the dash and the nudge for a few seconds, no applause.
    scoreTextElement.text(finalScore.text);
    scoreReviewElement.text(finalScore.review);
    await new Promise((resolve) => setTimeout(resolve, 3000));
  } else {
    await showFinalScoreWithAudio(
      scoreTextElement,
      finalScore.value,
      scoreReviewElement,
      finalScore,
      applause[finalScore.applause]
    );
  }
  scoreReviewElement.text("");
  scoreElement.hide();
}
