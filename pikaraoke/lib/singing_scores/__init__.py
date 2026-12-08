"""Singing scores: judge each performance from the singers' microphones.

How a song gets scored, start to finish:

1. The song starts. `recorder.MicRecorder` records the microphones to a WAV
   file. With a mixer sending one mic per channel, that is mic 1 on the left
   and mic 2 on the right.
2. In the background, `keys.detect_key` works out which key the song is in,
   once per song, and stores it with the song.
3. The song ends and the TV's score screen asks for the score. The
   `controller.ScoringController` stops the recording and hands it to
   `judging.score_recording`, which:
     - finds the pitch being sung every 10 ms (`pitch.track_pitch`),
     - groups that into held notes (`pitch.find_notes`),
     - and scores three things out of 100: are the notes in the song's key,
       are they sung in tune, and how much of the song was sung.
4. `storage.ScoreManager` saves the score against that performance, and ranks
   singers for the leaderboard.

Each module does one of those jobs:

    audio.py       read recordings and decode song files
    pitch.py       find the sung pitch, then the held notes
    keys.py        musical keys: naming them, and detecting a song's key
    judging.py     turn notes into the three sub-scores and a total
    recorder.py    run the microphone recording for each song
    controller.py  connect all of the above to the song's start and end
    storage.py     save scores and build the leaderboards
"""
