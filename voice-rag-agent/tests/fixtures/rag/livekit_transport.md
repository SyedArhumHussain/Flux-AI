# LiveKit Transport

## Room Lifecycle

LiveKit handles the real-time audio connection between the caller and the
agent. A room is created per call, the caller joins as a participant, and
the agent worker process joins as a second participant to receive and
publish audio tracks.

## Barge-In

When the caller starts speaking while the agent is still replying, LiveKit
surfaces this as an interruption event. The orchestration layer must
cancel the in-flight generation and text-to-speech synthesis for that turn
and start processing the new utterance immediately.

## Audio Tracks

Audio in and audio out are separate tracks. The agent subscribes to the
caller's inbound track for STT and publishes a synthesized outbound track
for TTS playback.
