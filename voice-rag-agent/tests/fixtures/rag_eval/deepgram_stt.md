# Speech-to-Text

## Streaming Transcription

The agent transcribes caller audio in real time using Deepgram's Nova-3
model. Nova-3 emits interim results as the caller is still speaking, and a
finalized transcript once an utterance boundary is detected. Only the
finalized transcript triggers the orchestration graph.

## Model Configuration

The default model identifier is `nova-3`, configured via
`DEEPGRAM_MODEL` in the environment. Language defaults to `en-US` via
`DEEPGRAM_LANGUAGE`. Finalization latency is budgeted at 150 milliseconds
on the critical path.

## Error Handling

If the Deepgram connection drops mid-call, the agent must reconnect
without dropping the in-progress utterance, buffering audio locally until
the streaming session resumes.
